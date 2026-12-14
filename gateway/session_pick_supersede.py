"""A newer model pick supersedes the one still stored for the session (``sessions.newest_pick_supersedes``).

A pick made while a turn runs is kept in the session's deferred slot until the turn boundary, where a
guarded one is asked and stays stored with its confirm token. Without this, a later pick that is itself
asked or refused leaves the stored one in place, so the next viewer to attach is asked about the older
pick, and the older pick's token still commits it. With it, each newer pick settles the stored one: an
asked pick replaces it (the attach re-ask then names the newest), a refused or reset pick clears it, a
deferred or applied pick already replaced or cleared it. The token of a pick that was replaced or
cleared is refused with ``pick_superseded``.
"""
import json
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

from gateway.session_persistence import authority_persistence

_KEPT_TOKENS = 8
# Refusals that judge the picked target itself. Fences (revision, generation), authorization and
# malformed requests say nothing about what the user now wants, so they leave the stored pick alone.
_TARGET_REFUSALS = {'model_resolution_failed'}


def supersede_enabled(authority):
    """Blocking: ``sessions.newest_pick_supersedes`` of the profile that owns *authority*'s store."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.config_effective import load_user_config_effective
    from gateway.session_local import profile_env_scope
    default = DEFAULT_CONFIG['sessions']['newest_pick_supersedes']
    home = Path(authority_persistence(authority).scope.profile_dir).resolve()
    with profile_env_scope(home):
        sessions = load_user_config_effective(home / 'config.yaml').get('sessions')
    raw = sessions.get('newest_pick_supersedes', default) if isinstance(sessions, dict) else default
    return raw if isinstance(raw, bool) else default


def stored_pick(authority, session_id):
    """The raw stored pick of *session_id*, or None."""
    stored = authority_persistence(authority).runtime.deferred_pick(session_id)
    return None if stored is None else stored.stored


def refuse_superseded_confirm(authority, session_id, payload, *, principal_id=None, request_id=None):
    """Refuse a confirmed pick whose token belongs to a pick a newer one replaced.

    An exact retry (the same request id of the same user, already committed) is the same user action
    and is not refused: applying the pick is what retired its token, and the commit answers the retry
    with its stored receipt.
    """
    token = payload.get('confirm') if isinstance(payload, dict) else None
    if not token:
        return
    if principal_id is not None and request_id is not None and authority_persistence(
            authority).runtime.has_mutation_receipt(principal_id, session_id, request_id):
        return
    if token in authority_persistence(authority).runtime.superseded_pick_tokens(session_id):
        raise AuthorityRefusal('pick_superseded', field='confirm',
                               detail='a newer model pick replaced the one this confirmation was for')


def _token(raw):
    return json.loads(raw).get('awaiting_confirm') if raw else None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def settle_newer_pick(authority, actor, ref, params, before, outcome):
    """Blocking, off the loop, under the session's mutation lock. *before* is the stored pick read
    before the newer pick ran; *outcome* is its result dict, or the refusing ``AuthorityRefusal``.
    Applied and deferred picks already cleared or replaced the stored one; this settles the rest and
    records the token of the pick that is gone."""
    status = outcome.get('status') if isinstance(outcome, dict) else None
    refused = isinstance(outcome, AuthorityRefusal)
    asked = status == 'confirmation_required'

    def settle(now, tokens):
        payload = params['payload'] if isinstance(params.get('payload'), dict) else {}
        if before is not None and now == before and (asked or status == 'noop'
                                                     or (refused and outcome.reason in _TARGET_REFUSALS)):
            old = json.loads(before)
            level = old.get('reasoning') if 'reasoning' not in payload else None
            if asked:
                pick = {'principal_id': actor.subject, 'request_id': params['request_id'],
                        'payload': {k: v for k, v in payload.items() if k != 'confirm'},
                        'application_id': 'deferred-pick:' + params['request_id'],
                        'awaiting_confirm': outcome['confirm'], **({'reasoning': level} if level else {})}
                now = _canonical(pick)
            elif level:
                now = _canonical({'reasoning': level})
            else:
                now = None
        gone = _token(before)
        if gone and gone != _token(now) and gone not in tokens:
            tokens.append(gone)
        if asked and outcome['confirm'] in tokens:
            tokens.remove(outcome['confirm'])
        return now, tokens[-_KEPT_TOKENS:]
    authority_persistence(authority).runtime.settle_deferred_pick(authority.epoch, session_id=ref.session_id,
                                                                  settle=settle)
