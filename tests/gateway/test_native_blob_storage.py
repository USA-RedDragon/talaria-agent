"""Exercise native retained media with bytes physically separate from profile files."""
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import session_ingress_media as media
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from session_rules.media import HOSTED_DOCUMENT_LINE


class RemoteBlobs:
    """Deterministic test transport with no local path semantics."""

    def __init__(self):
        self.objects = {}

    def local_path(self, key):
        return None

    def exists(self, key):
        return key in self.objects

    def put(self, key, data, *, content_type=None, if_absent=False):
        if if_absent and key in self.objects:
            raise FileExistsError(key)
        self.objects[key] = data.read() if hasattr(data, 'read') else data

    def get(self, key):
        try:
            return io.BytesIO(self.objects[key])
        except KeyError:
            raise FileNotFoundError(key) from None

    def stat(self, key):
        with self.get(key) as obj:
            return SimpleNamespace(key=key, size=len(obj.getvalue()), mtime=1)

    def delete(self, key):
        self.objects.pop(key, None)

    def list(self, prefix='', cursor=None, limit=1000):
        keys = sorted(key for key in self.objects if key.startswith(prefix))
        start = int(cursor or 0)
        stop = min(len(keys), start + min(limit, 2))
        return SimpleNamespace(items=tuple(self.stat(key) for key in keys[start:stop]),
                               cursor=str(stop) if stop < len(keys) else None)


@pytest.fixture
def remote(monkeypatch):
    store = RemoteBlobs()
    monkeypatch.setattr(media, 'storage_for_home', lambda home=None: store, raising=False)
    return store


def _stage(tmp_path, name='note.txt', data=b'authorized input'):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _remote_reference(name, data):
    digest = hashlib.sha256(data).hexdigest()
    return {'path': str(media.native_inputs_root() / digest / name), 'sha256': digest, 'size': len(data)}


def _key(reference):
    return Path(reference['path']).relative_to(get_hermes_home().resolve()).as_posix()


def test_capture_stores_authoritative_bytes_and_restore_materializes(remote, tmp_path):
    staging = _stage(tmp_path)
    references = media.capture_native_media([staging])
    [reference] = references
    target = Path(reference['path'])
    assert remote.objects == {_key(reference): staging.read_bytes()}
    assert not target.exists(), 'capture alone does not create a local retained copy'
    assert media.restore_native_media(references) == [str(target)]
    assert target.read_bytes() == staging.read_bytes()
    assert target.stat().st_mode & 0o077 == 0


def test_remote_restore_rejects_corrupt_object_even_with_matching_local_cache(remote):
    data = b'actual owned bytes'
    reference = _remote_reference('doc.txt', data)
    target = Path(reference['path'])
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    remote.objects[_key(reference)] = b'x' * len(data)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        media.restore_native_media([reference])
    assert target.read_bytes() == data


def test_remote_restore_does_not_resurrect_deleted_object_from_local_copy(remote):
    data = b'was previously retained'
    reference = _remote_reference('doc.txt', data)
    target = Path(reference['path'])
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        media.restore_native_media([reference])


def test_retained_media_key_survives_eviction_of_legacy_cache_layout(remote):
    home = get_hermes_home()
    data = b'legacy layout'
    digest = hashlib.sha256(data).hexdigest()
    target = home / 'document_cache' / 'native-inputs' / digest / 'old.txt'
    reference = {'path': str(target), 'sha256': digest, 'size': len(data)}
    assert not target.parent.parent.exists()
    remote.objects[f'cache/documents/native-inputs/{digest}/old.txt'] = data
    assert media.restore_native_media([reference]) == [str(target)]
    assert target.read_bytes() == data


def test_remote_capture_never_materializes_into_a_linked_cache(remote, tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    home = get_hermes_home()
    documents = home / 'cache' / 'documents'
    documents.parent.mkdir(parents=True, exist_ok=True)
    documents.symlink_to(outside, target_is_directory=True)
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        media.capture_native_media([_stage(tmp_path)])
    assert list(outside.iterdir()) == []
    assert remote.objects == {}


def test_retirement_deletes_remote_only_bytes_but_keeps_live_owner(remote, tmp_path, monkeypatch):
    from session_retention import collect_retired_media
    from tests.gateway.test_native_media_budget import _authority

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        [released, held] = media.capture_native_media([_stage(tmp_path, 'release.txt'), _stage(tmp_path, 'hold.txt')])
        assert not Path(released['path']).exists() and not Path(held['path']).exists()
        db.admissions.admit(epoch=authority.epoch, principal_id='actor', session_id='s', request_id='held',
                            payload={'text': 'held', 'native_text_v1': {'media': [held]}})
        db.admissions.record_retired_media([released, held])
        collect_retired_media(db, db.scope.profile_dir)
        assert remote.objects == {_key(held): b'authorized input'}
        assert [reference for _, reference in db.admissions.retired_candidates('media')] == [held]


def test_api_collection_paginates_remote_objects_and_respects_native_limits(remote, tmp_path, monkeypatch):
    from tests.gateway.test_native_media_budget import _authority

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        def api_ref(data):
            return _remote_reference('api_' + hashlib.sha256(data).hexdigest()[:32] + '.png', data)

        owned = api_ref(b'owned')
        orphaned = [api_ref(f'orphan {i}'.encode()) for i in range(5)]
        other = _remote_reference('ordinary.txt', b'not an API image')
        for reference, data in [(owned, b'owned'), (other, b'not an API image'),
                                *zip(orphaned, (f'orphan {i}'.encode() for i in range(5)))]:
            remote.objects[_key(reference)] = data
        db.admissions.admit(epoch=authority.epoch, principal_id='api', session_id='s', request_id='owned',
                            payload={'text': 'owned', 'api_turn_v1': {'media': [owned]}})
        assert media.collect_unheld_api_images(db) == len(orphaned)
        assert set(remote.objects) == {_key(owned), _key(other)}


def test_age_sweep_uses_remote_metadata_without_local_projection(remote, tmp_path, monkeypatch):
    from tests.gateway.test_native_media_budget import _authority

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        [reference] = media.capture_native_media([_stage(tmp_path)])
        db.admissions.admit(epoch=authority.epoch, principal_id='actor', session_id='s', request_id='old',
                            payload={'text': 'old', 'native_text_v1': {'media': [reference]}})
        started = db.admissions.claim(epoch=authority.epoch, session_id='s')
        db.admissions.settle(epoch=authority.epoch, admission_id=started.admission_id,
                             generation=started.generation, outcome='completed')
        assert media.sweep_settled_media(db, now=7 * 86400) == 1
        assert remote.objects == {}


def test_hosted_legacy_path_holds_same_object_as_canonical_candidate(remote, tmp_path, monkeypatch):
    from tests.gateway.test_native_media_budget import _authority

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        [canonical] = media.capture_native_media([_stage(tmp_path)])
        old = tmp_path / 'document_cache' / 'native-inputs' / canonical['sha256'] / 'note.txt'
        db.admissions.admit(epoch=authority.epoch, principal_id='actor', session_id='s', request_id='hosted:old',
                            payload={'text': f'Prompt{HOSTED_DOCUMENT_LINE}{old}\n'})
        assert media.release_unheld_media(db, [canonical]) == 0
        assert remote.objects == {_key(canonical): b'authorized input'}


def test_history_mention_keeps_object_when_both_layouts_are_candidates(remote, tmp_path, monkeypatch):
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.test_native_media_budget import _authority

    db, _ = _authority(tmp_path, monkeypatch)
    with db:
        [canonical] = media.capture_native_media([_stage(tmp_path)])
        old = tmp_path / 'document_cache' / 'native-inputs' / canonical['sha256'] / 'note.txt'
        legacy = {**canonical, 'path': str(old)}
        seed_session(db, 'history', 'local')
        seed_messages(db, 'history', {'role': 'user', 'content': f'It is saved at: {old}'})
        assert media.release_unheld_media(db, [canonical, legacy]) == 0
        assert remote.objects == {_key(canonical): b'authorized input'}


def test_history_replay_uses_verified_object_bytes_without_local_projection(remote):
    from agent.image_replay import replay_recent_images
    from tests.agent.test_image_replay import _PNG

    reference = _remote_reference('photo.png', _PNG)
    remote.objects[_key(reference)] = _PNG
    original = f"What is this?\n[Image attached at: {reference['path']}]\n[screenshot]"
    messages = [{'role': 'user', 'content': original}]
    assert replay_recent_images(messages, 1) == 1
    assert messages[0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    assert not Path(reference['path']).exists()


def test_hosted_preclaim_preserves_legacy_document_path_from_attested_manifest(remote):
    from gateway.session_hosted_attachments import attested_submission_payload, verify_attested_documents

    data = b'attested document'
    digest = hashlib.sha256(data).hexdigest()
    prompt = 'Read the file'
    attachments = [{'attachment_id': 'att_' + 'a' * 32, 'event_id': 'event', 'kind': 'file',
                    'name': 'doc.txt', 'mime': 'text/plain', 'size': len(data)}]
    expected = attested_submission_payload(prompt, attachments, [digest])
    path = get_hermes_home() / 'document_cache' / 'native-inputs' / digest / 'doc.txt'
    payload = {'text': prompt + HOSTED_DOCUMENT_LINE + str(path) + '\n'}
    assert expected != payload
    remote.objects[f'cache/documents/native-inputs/{digest}/doc.txt'] = data
    verify_attested_documents(attachments, [digest], prompt=prompt, committed=payload)
    assert path.read_bytes() == data


@pytest.mark.parametrize('directory', ('cache/images', 'image_cache'))
def test_admission_hydrates_authorized_dashboard_stage(remote, monkeypatch, directory):
    from hermes_cli import attachment_blobs
    from tests.agent.test_image_replay import _PNG

    monkeypatch.setattr(attachment_blobs, 'storage_for_home', lambda home=None: remote)
    path = get_hermes_home() / directory / 'dashboard_20261221_192700_c0ffee00_photo.png'
    remote.objects[path.relative_to(get_hermes_home()).as_posix()] = _PNG
    payload = media.admit_attachments([{'path': str(path), 'mime': 'image/png'}])
    [reference] = payload['attachments_v1']['media']
    assert remote.objects[_key(reference)] == _PNG


def test_recapture_of_corrupt_retained_object_is_storage_fault(remote, tmp_path):
    path = _stage(tmp_path)
    [reference] = media.capture_native_media([path])
    remote.objects[_key(reference)] = b'x' * reference['size']
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        media.capture_native_media([path])


@pytest.mark.asyncio
async def test_prompt_submit_blob_publication_is_off_owner_loop(remote, tmp_path, monkeypatch):
    import threading
    from tests.gateway.test_native_media_budget import _authority, _staged, _submit

    owner_thread = threading.get_ident()
    put = remote.put
    threads = []

    def record_put(*args, **kwargs):
        threads.append(threading.get_ident())
        return put(*args, **kwargs)

    monkeypatch.setattr(remote, 'put', record_put)
    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        await _submit(authority, 'blob', [_staged(tmp_path, 'example.png', 64)])
        assert threads and owner_thread not in threads


@pytest.mark.asyncio
@pytest.mark.parametrize('retired', (False, True))
async def test_api_retry_matches_legacy_receipt_after_layout_changes(api, owner, monkeypatch, retired):
    from blob_storage import Filesystem
    from gateway.session_api_turn import admit_api_turn, admit_api_turn_async
    from tests.gateway.test_api_image_capture_lease import _image

    home = get_hermes_home()
    legacy = home / 'document_cache'
    legacy.mkdir()
    sentinel = legacy / 'legacy-layout'
    sentinel.touch()
    monkeypatch.setattr(media, 'storage_for_home', Filesystem)
    args = {'session_id': 'migrated', 'request_id': 'same', 'user_message': _image(), 'conversation_history': []}
    _, _, saved = admit_api_turn(api, **args)
    [reference] = saved['payload']['api_turn_v1']['media']
    path = Path(reference['path'])
    assert path.is_relative_to(legacy)
    data = path.read_bytes()
    if retired:
        store = owner.persistence
        claimed = store.admissions.claim(epoch=owner.epoch, session_id='migrated')
        store.admissions.settle(epoch=owner.epoch, admission_id=claimed.admission_id,
                                generation=claimed.generation, outcome='completed')
        store.sessions.delete('migrated', media_root=str(media.native_inputs_root()))
    path.unlink()
    path.parent.rmdir()
    path.parent.parent.rmdir()
    sentinel.unlink()
    legacy.rmdir()
    backend = RemoteBlobs()
    canonical = f"cache/documents/native-inputs/{reference['sha256']}/{path.name}"
    if not retired:
        backend.objects[canonical] = data
    monkeypatch.setattr(media, 'storage_for_home', lambda home=None: backend)
    _, _, actual = await admit_api_turn_async(api, **args)
    assert actual['admission_id'] == saved['admission_id']
    assert backend.objects == ({} if retired else {canonical: data})
