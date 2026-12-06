"""``companion.*``: the Companion chat's notes and settings (logic in ``cron/companion_chat.py``).

Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare."""

from __future__ import annotations

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
profile_scoped = _registry.profile_scoped

_REFUSED = 4400


def _run(rid, call):
    from cron.companion_chat import CompanionError
    from hermes_constants import get_hermes_home
    try:
        return _ok(rid, call(get_hermes_home()))
    except CompanionError as exc:
        return _err(rid, _REFUSED, str(exc))


@method("companion.state")
@profile_scoped
def _(rid, params: dict) -> dict:
    from cron import companion_chat
    return _run(rid, companion_chat.state)


@method("companion.act")
@profile_scoped
def _(rid, params: dict) -> dict:
    from cron import companion_chat
    return _run(rid, lambda home: companion_chat.act(
        home, params["note_id"], params["action"], until=params.get("until")))


@method("companion.reply")
@profile_scoped
def _(rid, params: dict) -> dict:
    from cron import companion_chat
    return _run(rid, lambda home: companion_chat.reply(home, params["note_id"]))


@method("companion.fresh")
@profile_scoped
def _(rid, params: dict) -> dict:
    from cron import companion_chat
    return _run(rid, companion_chat.fresh)


@method("companion.settings")
@profile_scoped
def _(rid, params: dict) -> dict:
    from cron import companion_chat
    changes = {k: v for k, v in params.items() if k != "profile"}
    return _run(rid, lambda home: companion_chat.update_settings(home, changes))


def register(server) -> None:
    _registry.install(server)
    bind_module(globals(), server, skip=("_",))
