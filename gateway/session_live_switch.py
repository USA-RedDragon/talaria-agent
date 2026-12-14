"""A model pick made while a turn runs: asked once, applied at the turn's next model call.

``session.mutate`` keeps the pick in the session's deferred slot (``session_deferred_pick``). Two things used
to make it wait for the turn's end and ask twice: the guard question was put only at the turn boundary, and
the user's answer travelled as a token bound to the context at the time, so a turn that grew the context
re-asked at the boundary. Here the slot holds the decision with the pick:

* ``settle_busy_pick`` runs right after a pick is deferred: a guarded pick is asked now (``awaiting_confirm``),
  an unguarded one, or one whose confirm token is the one the slot asked for, is stored as ``approved``
  (who, when, how).
* an approved pick is honoured wherever it is applied (``APPROVED_PICK``): the drain's commit and an idle
  confirm skip the guard, whatever the context grew to.
* ``live_switch_hook`` is installed on the running turn's agent and called by the loop between tool results
  and the next request (never inside a tool call): an approved pick swaps the agent in place there, through
  ``agent.switch_model`` (client rebuild, compressor window, prompt-cache route). The durable policy commit
  still lands at the turn boundary, with no second question.
"""
import json
import logging
import time

logger = logging.getLogger(__name__)


def _approval(by, how, token=None):
    return {'by': by, 'at': int(time.time()), 'via': how, **({'token': token} if token else {})}


def _ask_token(stored_text):
    """The confirm token the stored slot asked for, or None."""
    try:
        return (json.loads(stored_text) or {}).get('awaiting_confirm') if stored_text else None
    except (TypeError, ValueError):
        return None


async def slot_text(authority, session_id):
    import asyncio
    from gateway.session_persistence import authority_persistence
    stored = await asyncio.to_thread(authority_persistence(authority).runtime.deferred_pick, session_id)
    return None if stored is None else stored.stored


async def approved_confirm(authority, session_id, payload):
    """Whether *payload*'s ``confirm`` is the token the slot's pick was asked with, for that same target: the
    user answered the question that was put, whatever the context became since."""
    token = payload.get('confirm') if isinstance(payload, dict) else None
    if not token:
        return False
    text = await slot_text(authority, session_id)
    if _ask_token(text) != token:
        return False
    asked = json.loads(text).get('payload') or {}
    return (asked.get('model'), asked.get('provider')) == (payload.get('model'), payload.get('provider'))


async def settle_busy_pick(authority, actor, ref, live, params, asked_before):
    """After a model pick was deferred behind a running turn: record its approval or put its question now.

    *asked_before* is whether the user's confirm token is the one the slot asked for (``approved_confirm``,
    read before the new pick replaced the slot)."""
    import asyncio
    from gateway.session_persistence import authority_persistence
    from gateway.session_mutation_model import is_model_reset, pick_guard_refusal
    from gateway.session_deferred_pick import ask_pick
    payload = params['payload']
    runtime = authority_persistence(authority).runtime
    stored = await asyncio.to_thread(runtime.deferred_pick, ref.session_id)
    if stored is None or 'payload' not in stored.pick or stored.pick['payload'] != payload:
        return  # superseded already
    pick = dict(stored.pick)
    if is_model_reset(payload):
        return  # a reset adopts the configured default at the boundary; it is never guarded
    if asked_before:
        approval = _approval(actor.subject, 'confirm', payload.get('confirm'))
    else:
        try:
            snapshot = await asyncio.to_thread(runtime.pick_snapshot, ref.session_id)
            result = await pick_guard_refusal(authority, live, payload, snapshot)
        except Exception:
            logger.warning('Deferred model pick on %s could not be checked yet; it is checked at the turn boundary',
                           ref.session_id, exc_info=True)
            return
        if result is not None:
            await ask_pick(authority, ref, live, stored.stored, pick, result)
            return
        approval = _approval(actor.subject, 'no_guard')
    await asyncio.to_thread(runtime.replace_deferred_pick, ref.session_id, stored=stored.stored,
                            pick={**pick, 'approved': approval})


def live_applied_model(authority, session_id):
    """The model a running turn's agent was swapped to whose durable commit still waits for the turn boundary,
    else None. The agent that holds it can be gone (a resume's policy refresh evicts it) before the commit
    lands; until then the stored policy still names the old model, so a reader with no agent asks here."""
    from gateway.session_persistence import authority_persistence
    try:
        stored = authority_persistence(authority).runtime.deferred_pick(session_id)
    except Exception:
        logger.debug('live-applied pick of %s unreadable', session_id, exc_info=True)
        return None
    return None if stored is None else stored.pick.get('live_applied') or None


def live_switch_hook(authority, session_id):
    """The callable the turn loop runs before every model request: swap the running agent to an approved
    deferred pick. Runs on the agent thread; every failure keeps the current model and the turn going."""
    def hook(agent):
        from gateway.session_persistence import authority_persistence
        store = authority_persistence(authority)
        stored = store.runtime.deferred_pick(session_id)
        if stored is None:
            return
        pick = stored.pick
        if 'approved' not in pick or 'live_applied' in pick or 'payload' not in pick:
            return
        if getattr(agent, '_live_switch_failed', None) == stored.stored:
            return
        payload = pick['payload']
        try:
            from gateway.session_mutation_model import is_model_reset
            if is_model_reset(payload):
                return
            result = _resolve(authority, session_id, agent, payload)
            agent.switch_model(new_model=result.new_model, new_provider=result.target_provider,
                               api_key=result.api_key, base_url=result.base_url, api_mode=result.api_mode,
                               capabilities=getattr(result, 'runtime_capabilities', None))
        except Exception:
            # Left in the slot: the turn boundary commits it (and names a refusal) as before.
            agent._live_switch_failed = stored.stored
            logger.warning('Live model swap on %s failed; it lands at the turn boundary', session_id, exc_info=True)
            return
        store.runtime.replace_deferred_pick(session_id, stored=stored.stored,
                                            pick={**pick, 'live_applied': result.new_model})
        live = authority.sessions.get(session_id)
        if live is not None:
            with live.event_stream.lock:
                live.event_stream.publish(session_id, {
                    'session_id': session_id, 'operation': 'model', 'status': 'applied', 'live': True,
                    'model': result.new_model, 'provider': result.target_provider}, event_type='session.updated')
    return hook


def _resolve(authority, session_id, agent, payload):
    """The switch result of *payload* from the agent's own current route, resolved as the commit resolves it."""
    from gateway.session_mutation_model import _provider_resolution_config
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import profile_read_scope, restore_policy
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.model_switch import switch_model
    snapshot = authority_persistence(authority).runtime.pick_snapshot(session_id)
    old = restore_policy(snapshot['receipt']['policy'])
    with profile_read_scope(old, authority):
        config = old.config(authority)
    resolution = config if old.follows_profile else _provider_resolution_config(authority, config,
                                                                                 old.ignore_user_config)
    result = switch_model(
        raw_input=payload['model'], current_provider=getattr(agent, 'provider', '') or '',
        current_model=getattr(agent, 'model', '') or '', current_base_url=getattr(agent, 'base_url', '') or '',
        current_api_key=getattr(agent, 'api_key', '') or '', explicit_provider=payload.get('provider', ''),
        is_global=False, user_providers=resolution.get('providers'),
        custom_providers=get_compatible_custom_providers(resolution))
    if not result.success:
        raise ValueError(result.error_message or 'model_resolution_failed')
    return result
