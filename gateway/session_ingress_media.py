"""Immutable blob references and private path projections for owner-only native admission.

The existing managed document cache supplies profile routing, delivery eligibility
and upload limits. Its flat age-based cleanup skips this retained subdirectory:
native bytes are released by ``release_admission_media`` once their row is
terminal and no live native input or retained API image context still holds them.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import threading
from blob_storage import Filesystem, storage_for_home
from hermes_constants import assert_named_profile_home_live, get_hermes_home
from hermes_dir_acl import make_user_dir

from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal
from session_rules.media import HOSTED_DOCUMENT_LINE as HOSTED_DOCUMENT_LINE
from utils import fsync_directory

logger = logging.getLogger(__name__)

_API_IMAGE_NAME = re.compile(r'api_[0-9a-f]{32}\.(png|jpg|gif|webp)')
_SHA256_NAME = re.compile(r'[0-9a-f]{64}')
_NATIVE_PREFIX = 'cache/documents/native-inputs/'
_LEGACY_NATIVE_PREFIX = 'document_cache/native-inputs/'


# Retained paths a capture published or reused whose admission has not committed or been refused
# yet: no committed row holds them, so ``release_unheld_media`` must treat them as held. The lock
# orders a capture's lease-then-publish against a release's lease-check-then-unlink, per path.
_leases = Counter()
_lease_lock = threading.Lock()
# Blocking I/O is ordered per path, never under the lease-state mutex that the
# event loop may need when ending an admission scope.
_path_locks = tuple(threading.Lock() for _ in range(128))
_lease_scope = ContextVar('native_media_lease_scope', default=None)
# One set per running release: the paths a capture published, reused or ended a lease on since that
# release began. Its held set is read in a write that ends before its unlinks, so an admission
# committed in between is only seen through its lease.
_releases = {}

def _path_lock(path):
    # A migrated legacy spelling and the canonical path may refer to the same key.
    return _path_locks[hash((path.parent.name, path.name)) % len(_path_locks)]


def _touch(path):
    for touched in _releases.values():
        touched.add(path)


class _CaptureScope(list):
    def __init__(self, authority):
        super().__init__()
        self.authority = authority
        self.all_paths = []
        self.abandoned = False
        self.write_started = False

    def append(self, path):
        super().append(path)
        self.all_paths.append(path)


@contextmanager
def capture_lease(authority=None):
    """Hold every path captured inside this block (capture through admission commit or refusal)
    against a concurrent release: an older turn's settlement or cancellation that names the same
    content-addressed bytes would otherwise unlink them before the new admission holds them."""
    scope = _CaptureScope(authority)
    token = _lease_scope.set(scope)
    try:
        yield scope
    finally:
        drop_capture_lease()
        _lease_scope.reset(token)


def drop_capture_lease(paths=None, *, scope=None):
    """End this scope's lease on *paths* (default: all) early, e.g. before a refused admission
    releases its own fresh capture, which its lease would otherwise keep from collection."""
    held = scope if scope is not None else _lease_scope.get()
    if not held:
        return
    with _lease_lock:
        for path in [path for path in held if paths is None or path in paths]:
            held.remove(path)
            _touch(path)
            _leases[path] -= 1
            if _leases[path] <= 0:
                del _leases[path]


async def abandon_capture(scope):
    """Mark *scope*'s capture abandoned and release it, once: no row can own these bytes. A no-op for no
    scope, a scope without an authority, or one already abandoned (its release ran or is arranged)."""
    if scope is None or scope.authority is None or scope.abandoned:
        return
    scope.abandoned = True
    await release_abandoned_capture(scope)


async def release_abandoned_capture(scope):
    """Collect every path published by an abandoned worker, including after its caller left."""
    if scope.authority is None:
        return
    drop_capture_lease(scope=scope)
    references = [{'path': path, 'sha256': Path(path).parent.name} for path in set(scope.all_paths)]
    if references:
        import asyncio
        from gateway.session_persistence import authority_persistence
        await asyncio.to_thread(release_unheld_media, authority_persistence(scope.authority), references)


async def run_capture_off_loop(fn, *args, **kwargs):
    """Keep the worker's completion observable when an admission waiter is cancelled."""
    import asyncio
    from gateway.session_runtime_workers import track_mutation

    scope = _lease_scope.get()
    work = asyncio.to_thread(fn, *args, **kwargs)
    authority = scope.authority if scope is not None else None
    capture = track_mutation(authority, work) if authority is not None else asyncio.create_task(work)
    try:
        return await asyncio.shield(capture)
    except asyncio.CancelledError:
        if authority is not None:
            scope.abandoned = True

            def finished(done):
                if not done.cancelled():
                    done.exception()
                track_mutation(authority, release_abandoned_capture(scope))

            capture.add_done_callback(finished)
        raise
    except BaseException:
        await abandon_capture(scope)
        raise


def native_inputs_store():
    """The store's path as the profile names it, unresolved. The one value ``make_user_dir`` gets:
    ``resolve()`` erases a link planted below the Hermes home (``cache/documents`` -> elsewhere),
    and an elevated grant on the resolved path would land outside the home with no home fence."""
    from gateway.platforms.base import get_document_cache_dir
    return get_document_cache_dir() / 'native-inputs'


def native_inputs_root():
    """This profile's content-addressed store of retained native inputs (``<root>/<sha256>/<name>``),
    resolved: what the identity checks compare against."""
    return native_inputs_store().resolve()


_media_root = native_inputs_root


def _blob_location():
    """Return the backend, logical local root, and its prefix in the backend.

    Default filesystem mode keeps the historic user-supplied cache redirect, without
    granting ACLs through it. Remote stores do not honor redirects: the logical root
    must stay below the profile, both for key derivation and for materialization.
    """
    home = get_hermes_home().resolve()
    assert_named_profile_home_live(get_hermes_home())
    backend = storage_for_home(home)
    configured = native_inputs_store()
    root = configured.resolve()
    if isinstance(backend, Filesystem):
        try:
            prefix = configured.relative_to(get_hermes_home()).as_posix()
        except ValueError:
            # The explicit cache directory override is a supported local path.
            return Filesystem(root), root, ''
        if home / prefix != root:
            return Filesystem(root), root, ''
    else:
        prefix = configured.relative_to(get_hermes_home()).as_posix()
        if (home / prefix != root or prefix + '/' not in {_NATIVE_PREFIX, _LEGACY_NATIVE_PREFIX}
                or (home / _NATIVE_PREFIX).resolve() != home / _NATIVE_PREFIX):
            raise ValueError('redirected native input root')
        root, prefix = home / _NATIVE_PREFIX, _NATIVE_PREFIX.rstrip('/')
    return backend, root, prefix + '/'


def _legacy_root(root):
    return root.parents[2] / _LEGACY_NATIVE_PREFIX


def _path_spellings(path, backend, root):
    if not isinstance(backend, Filesystem) and path.parent.parent in (root, _legacy_root(root)):
        return (str(root / path.parent.name / path.name),
                str(_legacy_root(root) / path.parent.name / path.name))
    return (str(path),)


def committed_native_inputs_root():
    """The logical root for new committed references, independent of cache eviction."""
    return _blob_location()[1]


def same_native_media_path(left, right):
    """Compare only admissible native paths, accounting for the legacy S3 spelling."""
    if left == right:  # The expected path was built from the authenticated manifest.
        return True
    backend, root, prefix = _blob_location()
    left, right = Path(left), Path(right)
    return (_blob_key(left, left.parent.name, backend, root, prefix)
            == _blob_key(right, right.parent.name, backend, root, prefix))


def native_media_size(path):
    """Size lookup for a previously matched prompt-document path."""
    backend, root, prefix = _blob_location()
    path = Path(path)
    return backend.stat(_blob_key(path, path.parent.name, backend, root, prefix)).size


def legacy_native_references(references):
    """Legacy spelling of an already validated canonical batch, for exact API retries."""
    if not references:
        return None
    backend, root, prefix = _blob_location()
    if isinstance(backend, Filesystem):
        return None
    result = []
    for reference in references:
        path = Path(reference['path'])
        _blob_key(path, reference['sha256'], backend, root, prefix)
        result.append({**reference, 'path': str(_legacy_root(root) / path.parent.name / path.name)})
    return result



def _blob_key(path, digest, backend, root, prefix):
    roots = (root,) if isinstance(backend, Filesystem) else (root, _legacy_root(root))
    if (path.parent.parent not in roots or path.parent.name != digest
            or not _SHA256_NAME.fullmatch(digest) or path.resolve() != path):
        raise ValueError('foreign or aliased media reference')
    return f'{prefix}{digest}/{path.name}'


def _checked_blob(backend, key, digest, expected_size, output=None):
    """Check and optionally copy the same stream, bounding even malformed objects."""
    if type(expected_size) is not int or expected_size < 0:
        raise ValueError('invalid media size')
    actual = hashlib.sha256()
    size = 0
    with backend.get(key) as source:
        while chunk := source.read(min(1024 * 1024, expected_size - size + 1)):
            size += len(chunk)
            if size > expected_size:
                raise ValueError('changed media size')
            actual.update(chunk)
            if output is not None:
                output.write(chunk)
    if size != expected_size:
        raise ValueError('changed media size')
    if actual.hexdigest() != digest:
        raise ValueError('changed media bytes')


# Public ``prompt.submit`` attachments: a local client stages image bytes in the
# profile image cache (where messaging adapters stage downloads), the authority
# commits them as immutable bytes at admission so no later mutation or cache
# cleanup of the staging file can change what executes.
_ATTACHMENT_MIMES = frozenset({'image/png', 'image/jpeg', 'image/gif', 'image/webp'})
_ATTACHMENT_LIMIT = 10
_IMAGE_EXT = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/gif': '.gif', 'image/webp': '.webp'}


def sniff_image_mime(data):
    """The admission image type the bytes really are (png/jpeg/gif/webp), else ``None``."""
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if data[:6] in (b'GIF87a', b'GIF89a'):
        return 'image/gif'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    return None


def admit_attachments(attachments, *, admitted=None):
    """Wire ``attachments: [{path, mime}]`` -> committed payload fields (``{}`` when absent).

    ``admitted()`` returns the durable admission already holding this request's identity (or
    ``None``): a lost-ACK retry whose disposable staging file is gone reconciles against it."""
    if attachments is None:
        return {}
    if (not isinstance(attachments, list) or not attachments or len(attachments) > _ATTACHMENT_LIMIT
            or any(not isinstance(item, dict) or set(item) != {'path', 'mime'}
                   or not isinstance(item['path'], str) or item['mime'] not in _ATTACHMENT_MIMES
                   for item in attachments)):
        raise AuthorityRefusal('invalid_params')
    from gateway.platforms.base import get_image_cache_dir, get_inbound_media_max_bytes
    from hermes_cli.attachment_blobs import attachment_blob_key, materialize_attachment

    staging = get_image_cache_dir().resolve()
    home = get_hermes_home().resolve()
    allowed = ('cache/images', 'image_cache')
    paths = [Path(item['path']) for item in attachments]
    for path in paths:
        if not path.is_absolute():
            raise AuthorityRefusal('invalid_params')
        resolved = path.resolve()
        if resolved.parent == staging:
            continue  # existing local staging contract, including configured cache roots
        if resolved != path or not attachment_blob_key(home, path, allowed_dirs=allowed):
            raise AuthorityRefusal('invalid_params')
    mimes = [item['mime'] for item in attachments]
    row = admitted() if admitted is not None else None
    committed = row['payload'].get('attachments_v1') if row is not None else None
    try:
        # The public attachment path already passed the owner-local staging fence.
        # Only app-generated names may hydrate; unrelated paths never probe blob storage.
        for path in paths:
            if not path.exists() and not path.is_symlink():
                try:
                    materialize_attachment(home, path, allowed_dirs=allowed,
                                           max_bytes=max(0, get_inbound_media_max_bytes()) or None)
                except FileNotFoundError:
                    pass  # lost-ACK retry still reconciles against committed bytes
        hashes = _attachment_hashes(paths)
    except (OSError, ValueError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    if None in hashes:
        if (committed is None or [Path(r['path']).name for r in committed['media']] != [p.name for p in paths]
                or committed['media_types'] != mimes):
            raise AuthorityRefusal('invalid_params')
        if any(digest is not None and digest != reference['sha256']
               for digest, reference in zip(hashes, committed['media'])):
            raise AuthorityRefusal('admission_conflict', **ADMITTED_REQUEST_CONFLICT)
        retry = True
    else:
        # Retry identity is the committed bytes, not the disposable staging name.
        retry = (committed is not None and committed['media_types'] == mimes
                 and [r['sha256'] for r in committed['media']] == hashes)
    if retry:
        # A live row still executes these bytes, so they must verify; a terminal row is
        # exact-retry evidence by digest only. ``admissions.admit`` still checks the digest.
        if row['status'] != 'terminal':
            restore_native_media(committed['media'])
        return {'attachments_v1': committed}
    return {'attachments_v1': {'media': capture_native_media(paths, single_link=True), 'media_types': mimes}}


def ingress_fingerprint(payload, raw=None):
    """SHA-256 of a delivery as received: its prepared payload and the provider payload the hook also
    sees (``raw_message``: a webhook's parsed, route-script-transformed body; None on relay, whose
    wire fields are all in the payload). Transport headers (delivery id, signature, attempt counters,
    timestamps) never reach the hook and are not hashed. Media count by bytes: a redelivery
    re-captures them under a fresh staging name (``reconcile_native_retry``)."""
    envelope = {**payload['native_text_v1']}
    envelope.pop('ingress_sha256', None)
    if 'media' in envelope:
        envelope['media'] = [[media['sha256'], media['size']] for media in envelope['media']]
    received = {**payload, 'native_text_v1': envelope}
    if raw is not None:
        received = {'payload': received, 'raw_message': raw}
    canonical = json.dumps(received, sort_keys=True, separators=(',', ':'), default=repr)
    return hashlib.sha256(canonical.encode()).hexdigest()


# Native event fields an adapter fills in on arrival, not from the provider: the history a thread's
# first reply re-fetches in a fresh process. A redelivery of the same message may differ in these alone.
_ARRIVAL_EVENT_FIELDS = ('channel_context',)


def _committed_arrival_context(payload, retained):
    """Keep committed arrival context and native Slack's re-fetched sender display name."""
    envelope = payload['native_text_v1']
    event = {key: value for key, value in envelope.get('event', {}).items()
             if key not in _ARRIVAL_EVENT_FIELDS}
    committed = retained['native_text_v1'].get('event', {})
    event.update({key: committed[key] for key in _ARRIVAL_EVENT_FIELDS if key in committed})
    envelope = {**envelope, 'event': event}
    source = envelope.get('source', {})
    prior = retained['native_text_v1'].get('source', {})
    # Slack resolves this label from users.info on each fresh process. It is not sender
    # identity. Never replace IDs or other source fields, nor a relay's sealed source.
    if (source.get('platform') == prior.get('platform') == 'slack'
            and source.get('user_id') and source['user_id'] == prior.get('user_id')
            and 'relay' not in envelope.get('provenance', {})):
        source = {key: value for key, value in source.items() if key != 'user_name'}
        if 'user_name' in prior:
            source['user_name'] = prior['user_name']
        envelope['source'] = source
    return {**payload, 'native_text_v1': envelope}


def reconcile_native_retry(store, *, principal_id, session_id, request_id, payload, raw=None):
    """A redelivered native message (lost provider ACK, Relay buffer replay) re-downloads its media
    under a fresh disposable staging name, so its captured path differs from the committed one.
    Retry identity is the committed bytes, not that name: when this exact identity already holds
    the same digests and sizes in the same order, the committed references stand in for the fresh
    capture (whose now-unowned copy is collected) and the admission digest decides the rest, so
    changed bytes or any other changed field still conflict. A delivery committed in
    ``pre_gateway_dispatch``-rewritten form resolves to its committed payload when the resend matches
    the fingerprint recorded at ingress (``ingress_fingerprint``); a changed resend, or a row
    committed before fingerprints, is compared exactly as above. *store* is a storage interface handle.

    Arrival time is not retry identity either: an adapter with no provider time (email) stamps each
    fetch with local time, so the committed row's ``timestamp`` stands in before any comparison. The
    same holds for the thread history an adapter re-fetches for the first reply of a thread in a fresh
    process (Slack's ``channel_context``, after a restart): the committed row's stands in (or its
    absence does), so a provider's redelivery of the message is the admission it already is.
    Native Slack also re-fetches the sender's display name: with the same user id, the committed
    source's ``user_name`` stands in. Sender IDs and relay-sealed sources are never substituted."""
    fresh = payload.get('native_text_v1', {}).get('media') or []
    row = store.admissions.find(principal_id=principal_id, session_id=session_id, request_id=request_id)
    retained = row.payload if row is not None else {}
    if 'timestamp' in retained.get('native_text_v1', {}) and 'native_text_v1' in payload:
        payload = {**payload, 'native_text_v1': {**payload['native_text_v1'],
                                                 'timestamp': retained['native_text_v1']['timestamp']}}
    if row is not None and 'native_text_v1' in retained and 'native_text_v1' in payload:
        payload = _committed_arrival_context(payload, retained)
    recorded = retained.get('native_text_v1', {}).get('ingress_sha256')
    if recorded is not None and recorded == ingress_fingerprint(payload, raw):
        resolved = retained
    else:
        committed = retained.get('native_text_v1', {}).get('media')
        if not fresh or not committed or [(r['sha256'], r['size']) for r in committed] != [
                (r['sha256'], r['size']) for r in fresh]:
            return payload
        resolved = {**payload, 'native_text_v1': {**payload['native_text_v1'], 'media': committed}}
    committed = resolved['native_text_v1'].get('media', [])
    if committed and row.status != 'terminal':
        # A live row still executes these bytes, so they must verify (a terminal one is digest evidence).
        restore_native_media(committed)
    kept = {reference['path'] for reference in committed}
    unowned = [reference for reference in fresh if reference['path'] not in kept]
    if unowned:
        drop_capture_lease({reference['path'] for reference in unowned})
        release_unheld_media(store, unowned, retain_history=False)
    return resolved

def _attachment_hashes(paths):
    hashes = []
    for path in paths:
        try:
            # Staging must not provide a second name for a file outside it.
            with _open_regular(path, single_link=True) as source:
                hashes.append(hashlib.file_digest(source, 'sha256').hexdigest())
        except FileNotFoundError:
            # One pruned file cannot skip validation of the remaining batch.
            hashes.append(None)
    return hashes


def restore_attachments(payload):
    """Committed attachment fields -> ``MessageEvent`` media kwargs (``{}`` for text-only rows)."""
    data = payload.get('attachments_v1')
    if not data:
        return {}
    return {'media_urls': restore_native_media(data['media']), 'media_types': list(data['media_types'])}


def _open_regular(path, *, single_link=False):
    if not path.is_absolute() or path.is_symlink():
        raise ValueError('native media must be a local regular file')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0))
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or (single_link and info.st_nlink != 1):
        os.close(fd)
        raise ValueError('native media must be a regular file')
    return os.fdopen(fd, 'rb')


def capture_native_media(paths, *, single_link=False):
    from gateway.platforms.base import get_inbound_media_max_bytes
    references = []
    limit = max(0, get_inbound_media_max_bytes())
    # ``gateway.max_inbound_media_bytes`` bounds the whole admission, not each file: with
    # per-file caps alone ten attachments could commit ~1.25 GiB of retained bytes per turn.
    total = 0
    # Only private snapshots belong exclusively to this batch. Published aliases
    # can be reused by another capture before either admission is committed.
    staged = []
    try:
        if not paths:
            return references
        try:
            backend, root, prefix = _blob_location()
        except ValueError as exc:
            raise AuthorityRefusal('invalid_params') from exc
        for value in paths:
            _capture_file(Path(value), limit, total, references, staged, root, single_link)
            total = sum(reference['size'] for reference in references)
        if not references:
            return references
        keys = [_blob_key(Path(ref['path']), ref['sha256'], backend, root, prefix) for ref in references]
        for reference, key in zip(references, keys):
            # Detect a pre-existing damaged byte stream before publishing any batch member.
            try:
                if backend.exists(key):
                    _checked_blob(backend, key, reference['sha256'], reference['size'])
            except (OSError, ValueError) as exc:
                raise AuthorityRefusal('storage_unavailable') from exc
        for temporary, reference, key in zip(staged, references, keys):
            target = Path(reference['path'])
            local = backend.local_path(key)
            if local is not None and local.resolve() == target:
                make_user_dir(native_inputs_store() / target.parent.name, mode=0o700, parents=True, exist_ok=True)
            with _path_lock(target):
                with _lease_lock:
                    scope = _lease_scope.get()
                    if scope is not None:
                        scope.append(str(target))
                        _leases[str(target)] += 1
                    _touch(str(target))
                home = get_hermes_home()
                assert_named_profile_home_live(home)
                content_type = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
                try:
                    with _open_regular(temporary) as source:
                        backend.put(key, source, content_type=content_type, if_absent=True)
                except FileExistsError:
                    try:
                        _checked_blob(backend, key, reference['sha256'], reference['size'])
                    except (OSError, ValueError) as exc:
                        raise AuthorityRefusal('storage_unavailable') from exc
                    if local is not None and local.resolve() == target:
                        os.utime(target, follow_symlinks=False)
                    else:
                        # Preserve retention age on remote recapture too, without changing bytes.
                        with _open_regular(temporary) as source:
                            backend.put(key, source, content_type=content_type)
                else:
                    try:
                        assert_named_profile_home_live(home)
                    except FileNotFoundError:
                        backend.delete(key)
                        raise
            if local is not None and local.resolve() == target:
                for directory in (target.parent, root, root.parent, root.parent.parent, root.parent.parent.parent):
                    fsync_directory(directory)
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)
    return references


def _capture_file(path, limit, total, references, staged, root, single_link):
    from gateway.platforms.base import validate_inbound_media_size
    try:
        source = _open_regular(path, single_link=single_link)
    except (OSError, ValueError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    with source:
        fd, name = tempfile.mkstemp(prefix='hermes-native-capture-')
        temporary = Path(name)
        staged.append(temporary)
        with os.fdopen(fd, 'wb') as output:
            digest, size = hashlib.sha256(), 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                try:
                    validate_inbound_media_size(total + size, max_bytes=limit)
                except ValueError as exc:
                    raise AuthorityRefusal('invalid_params') from exc
                digest.update(chunk)
                output.write(chunk)

        target = root / digest.hexdigest() / path.name
        if target.parent.resolve() != target.parent:
            raise AuthorityRefusal('invalid_params')
        reference = {'path': str(target), 'sha256': digest.hexdigest(), 'size': size}
        references.append(reference)


def validate_media_batch_size(sizes):
    """Preflight validated manifest sizes before materializing any batch member."""
    from gateway.platforms.base import get_inbound_media_max_bytes, validate_inbound_media_size
    try:
        validate_inbound_media_size(sum(sizes), max_bytes=max(0, get_inbound_media_max_bytes()))
    except ValueError as exc:
        raise AuthorityRefusal('invalid_params') from exc


def hosted_document_references(request_id, payload):
    """Retained document references a hosted admission's prompt names (``[]`` for other rows).

    Only content-addressed names under this profile's retained root count, and never an API
    image name: those are held by ``api_turn_v1`` in every status, so a member's prompt text
    can name one without gaining deletion authority over it."""
    from session_rules.media import hosted_document_references as references
    return references(request_id, payload, _media_root())


def admission_media_references(payload):
    """Native references eligible as deletion candidates after terminal settlement."""
    return list(payload.get('attachments_v1', {}).get('media', ())) + list(
        payload.get('native_text_v1', {}).get('media', ()))


def _file_identity(path):
    saved = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(saved.st_mode) or not saved.st_ino:
        raise ValueError('uncertain native file identity')
    return saved.st_dev, saved.st_ino


def _held_file_identities(paths, root):
    identities = set()
    try:
        for value in paths:
            path = Path(value)
            if path.parent.parent != root or path.parent.resolve() != path.parent:
                return None
            identities.add(_file_identity(path))
    except (OSError, ValueError):
        return None
    return identities


def release_admission_media(store, admission_id):
    """Delete eligible terminal native bytes unless another retained input holds them.

    Terminal rows are exact-retry evidence by digest only; their bytes are not
    replayed. Rows that are not terminal (queued, started, unknown) may still
    execute, so any path they reference stays on disk; API image references stay
    on disk in every status because they remain history context after settlement,
    and are holders only (see ``collect_unheld_api_images``). Different regular
    files can collect independently; physical aliases and uncertain stat results
    retain conservatively. A shared hardlink can consequently retain an extra old alias.
    *store* is a storage interface handle.
    """
    row = store.admissions.get(admission_id=admission_id)
    if row is None or row.status != 'terminal':
        return 0
    api_turn = row.payload.get('api_turn_v1', {})
    if api_turn.get('media') or isinstance(api_turn.get('history'), list):
        # Settled: inline base64 of committed images and the client history are redundant row weight.
        from gateway.session_api_media import compact_settled_api_payloads
        compact_settled_api_payloads(store, admission_id)
    # Native and hosted inputs are named in the prompt the transcript keeps ("It is saved at: <path>"),
    # so they are history context like an API image: they go once no live row and no transcript row
    # names them, never while a follow-up turn can still be told to read them. Session deletion
    # collects them through ``retire_media``; ``sweep_settled_media`` bounds the rest at main's 24 h.
    released = release_unheld_media(store, admission_media_references(row.payload))
    released += release_unheld_media(store, hosted_document_references(row.request_id, row.payload))
    return released + sweep_settled_media(store)


_SWEEP_INTERVAL_S = 3600
_last_sweep = {}


def sweep_settled_media(store, *, now=None):
    """At most hourly per store: collect settled native/attachment inputs older than
    ``MEDIA_CACHE_MAX_AGE_HOURS`` whatever the transcript says, as main's age-based document cache
    cleanup did for the staging copy the note used to name. A live admission or an in-flight capture
    still holds its bytes; API images and hosted documents keep their own owners."""
    import time
    from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
    now = time.time() if now is None else now
    key = store.scope.hermes_home_key
    if now - _last_sweep.get(key, 0) < _SWEEP_INTERVAL_S:
        return 0
    _last_sweep[key] = now
    cutoff = now - MEDIA_CACHE_MAX_AGE_HOURS * 3600
    stale = {}
    backend, root, prefix = _blob_location()
    for media in store.admissions.settled_media():
        for reference in media:
            try:
                blob_key = _blob_key(Path(reference['path']), reference['sha256'], backend, root, prefix)
                if backend.stat(blob_key).mtime < cutoff:
                    stale[reference['path']] = reference
            except (OSError, ValueError):
                continue
    return release_unheld_media(store, list(stale.values()), retain_history=False) if stale else 0


def collect_unheld_api_images(store):
    """Collect retained API images no admission holds any more: deleting a chat retires its
    admissions and erases their references, so those bytes have no owner left. Only the exact
    name ``commit_api_images`` gives (``api_<sha256[:32]><ext>`` under its own digest) is a
    candidate; retained hosted documents are held by prompt text, never by a media reference.

    Candidates are enumerated from the ACTIVE home's media root while ownership is decided by
    *store*, a storage interface handle: a sweep whose store belongs to another profile would see
    every image here as unowned, so it collects nothing."""
    from hermes_constants import get_hermes_home
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import store_location
    if store.scope.profile_dir != get_hermes_home().resolve():
        logger.warning(
            'Skipped retained API image collection: %s is not the active profile store', store_location(store.scope))
        return 0
    try:
        backend, root, prefix = _blob_location()
        cursor = None
        candidates = []
        while True:
            page = backend.list(prefix, cursor=cursor)
            for item in page.items:
                path = root / item.key.removeprefix(prefix)
                digest = path.parent.name
                if (path.parent.parent == root and _SHA256_NAME.fullmatch(digest)
                        and _API_IMAGE_NAME.fullmatch(path.name) and path.name[4:36] == digest[:32]):
                    candidates.append({'path': str(path), 'sha256': digest})
            cursor = page.cursor
            if cursor is None:
                break
        return release_unheld_media(store, candidates)
    except (sqlite3.DatabaseError, OSError, ValueError, *STORE_FAILURES):
        # Callers run after a committed delete or during startup recovery: neither may fail on it.
        # ``DatabaseError`` also covers a corrupt store, not only ``OperationalError`` (locked, limits).
        logger.exception('API image collection failed; files stay for the next sweep')
        return 0


def _collectable(references, backend, root, prefix):
    for reference in references:
        try:
            key = _blob_key(Path(reference['path']), reference['sha256'], backend, root, prefix)
            # Physical absence matters to local inode checks. For remote keys do
            # not issue a network HEAD before the DB eliminates all held objects.
            if not isinstance(backend, Filesystem) or backend.exists(key):
                yield reference
        except (OSError, ValueError):
            continue


def missing_native_references(references):
    """Indices of verified-absent keys; I/O failures leave retirement records retryable."""
    backend, root, prefix = _blob_location()
    for index, reference in enumerate(references):
        try:
            key = _blob_key(Path(reference['path']), reference['sha256'], backend, root, prefix)
            if not backend.exists(key):
                yield index
        except (OSError, ValueError):
            continue


def _unlink_unheld(references, held, identities, touched, backend, root, prefix):
    """Unlink each reference outside *held* that no capture lease, *touched* path or held file
    identity keeps; the count."""
    released = 0
    for reference in references:
        path = Path(reference['path'])
        if reference['path'] in held:
            continue
        try:
            with _path_lock(path):
                with _lease_lock:
                    if any(alias in _leases or alias in touched for alias in _path_spellings(path, backend, root)):
                        continue
                key = _blob_key(path, reference['sha256'], backend, root, prefix)
                local = backend.local_path(key)
                if local is not None and _file_identity(local) in identities:
                    continue
                if local is None or local != path:
                    if not backend.exists(key):
                        continue  # already gone, including another spelling in the same batch
                    # Keep the object retryable if local projection eviction fails.
                    mirror = Filesystem(get_hermes_home().resolve())
                    for prefix_ in (_NATIVE_PREFIX, _LEGACY_NATIVE_PREFIX):
                        relative = f"{prefix_}{path.parent.name}/{path.name}"
                        mirror.delete(relative)
                backend.delete(key)
            released += 1
            path.parent.rmdir()
        except (OSError, ValueError):
            continue
    return released


def release_unheld_media(store, references, *, retain_history=True):
    """Delete unowned references, preserving accepted admission and retained transcript owners.

    The history owner check is one read-snapshot pass over messages, outside the write lock; under
    the lock only rows inserted after that snapshot (an indexed id range) are re-checked. A new
    transcript mention of a retained image comes from an admission holding it (re-checked under the
    lock) or from a copied row (branch/compress insert, caught by the range). *store* is a storage
    interface handle: the held set is computed under its writer and the unlinks follow its commit,
    skipping every path a capture published, reused or ended a lease on since the release began: an
    admission that committed after the held set was read held such a lease until its commit."""
    if not references:
        return 0
    backend, root, prefix = _blob_location()
    # A storage handle from another profile cannot prove that active-profile
    # remote bytes are unheld. Default filesystem preserves its legacy scope.
    if not isinstance(backend, Filesystem) and store.scope.profile_dir != get_hermes_home().resolve():
        return 0
    touched = set()
    with _lease_lock:
        _releases[id(touched)] = touched
    try:
        references = list(_collectable(references, backend, root, prefix))
        if not references:
            return 0
        last_id = 0
        if retain_history:
            last_id, seen = store.admissions.history_mentions(references)
            if not isinstance(backend, Filesystem):
                # The ledger projects one spelling per digest/name match. A transcript
                # holding either path protects the single authoritative object key.
                seen = {alias for value in seen for alias in _path_spellings(Path(value), backend, root)}
            references = [reference for reference in references if reference['path'] not in seen]
            if not references:
                return 0
        found = store.admissions.unheld_media(references, after_id=last_id, retain_history=retain_history,
                                              media_root=str(root))
        # Remote object keys have no aliases; retain conservative inode checks
        # in default filesystem mode, including its explicit legacy redirect.
        if isinstance(backend, Filesystem):
            identities = _held_file_identities(found.held, root)
            held = found.held
        else:
            identities = set()
            held = set(found.held)
            for value in found.held:
                held.update(_path_spellings(Path(value), backend, root))
        return 0 if identities is None else _unlink_unheld(
            found.candidates, held, identities, touched, backend, root, prefix)
    finally:
        with _lease_lock:
            del _releases[id(touched)]


def restore_native_media(references):
    if not references:
        return []
    paths = []
    try:
        backend, root, prefix = _blob_location()
        for reference in references:
            if set(reference) != {'path', 'sha256', 'size'}:
                raise ValueError('invalid media reference')
            path = Path(reference['path'])
            digest, size = reference['sha256'], reference['size']
            key = _blob_key(path, digest, backend, root, prefix)
            local = backend.local_path(key)
            if local is not None and local.resolve() == path:
                _checked_blob(backend, key, digest, size)
            else:
                # A local copy is not proof of object existence or integrity. Check the
                # actual stream before exposing any copy, under the original logical path.
                with _path_lock(path), tempfile.TemporaryFile() as snapshot:
                    _checked_blob(backend, key, digest, size, snapshot)
                    home = get_hermes_home().resolve()
                    assert_named_profile_home_live(get_hermes_home())
                    mirror = Filesystem(home)
                    mirror_key = path.relative_to(home).as_posix()
                    snapshot.seek(0)
                    try:
                        mirror.put(mirror_key, snapshot, if_absent=True)
                    except FileExistsError:
                        _checked_blob(mirror, mirror_key, digest, size)
            paths.append(str(path))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    return paths


def read_native_media_bytes(path, *, size=None):
    """Read the bounded, digest-verified snapshot directly for byte consumers, not a mirror."""
    from io import BytesIO
    from gateway.platforms.base import get_inbound_media_max_bytes
    backend, root, prefix = _blob_location()
    path = Path(path)
    digest = path.parent.name
    key = _blob_key(path, digest, backend, root, prefix)
    size = backend.stat(key).size if size is None else size
    limit = max(0, get_inbound_media_max_bytes())
    if limit and size > limit:
        raise ValueError('retained media exceeds current size limit')
    output = BytesIO()
    _checked_blob(backend, key, digest, size, output)
    return output.getvalue()
