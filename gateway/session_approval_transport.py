"""How a background child's approval reaches a local chat while no turn of it runs.

A local chat's viewers read the session itself, so a subagent's card is registered with the session authority
(``register_background_approval``: outside any turn's generation, listed on an idle chat, answerable by the hub)
instead of through a turn's notifier. ``tools.approval.set_session_transport_resolver`` takes ``resolver_for``.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _local_chat_id(session_key: str) -> str | None:
    """The chat id of a ``<ns>:local:dm:<chat_id>`` session key, else None."""
    parts = (session_key or "").split(":")
    return parts[-1] if len(parts) >= 4 and parts[-3] == "local" and parts[-2] == "dm" and parts[-1] else None


def resolver_for(runner):
    def resolve(session_key: str):
        chat_id = _local_chat_id(session_key)
        if chat_id is None:
            return None
        from gateway.session_authorities import active_authority
        authority = active_authority(runner)
        if authority is None:
            return None

        def notify(data: dict) -> None:
            from tools.approval_context import _get_approval_timeout
            if not authority.register_background_approval(chat_id, session_key, data,
                                                          timeout_s=int(_get_approval_timeout())):
                raise RuntimeError("the chat is not in memory: its viewers cannot be shown the card")

        return notify

    return resolve
