"""The ``compression`` settings that decide what a handoff carries, applied to any compressor however it is built.

Agent init, the gateway's ``session.mutate compress`` and every other place that builds a compressor go
through :func:`apply_handoff_settings`, so no compaction path can drop the decision ledger, the restored
files, the active skill or the user's standing rules because its compressor was built without them.
"""

from __future__ import annotations

import contextlib
from typing import Any

HANDOFF_INT_KEYS = ("decision_ledger_chars", "restore_budget_chars", "pin_user_rules_chars", "keep_last_skill_chars")
SUMMARY_STYLES = ("legacy", "structured", "compact")


def _count(value: Any) -> int:
    from agent.agent_init import _parse_config_int

    return max(0, _parse_config_int(value, 0))


def apply_handoff_settings(compressor: Any, compression: Any) -> None:
    """Set *compressor*'s handoff settings from the ``compression`` config section (absent keys: off)."""
    cfg = compression if isinstance(compression, dict) else {}
    for key in HANDOFF_INT_KEYS:
        with contextlib.suppress(Exception):
            setattr(compressor, key, _count(cfg.get(key, 0)))
    style = str(cfg.get("summary_style") or "legacy").strip().lower()
    with contextlib.suppress(Exception):
        compressor.summary_style = style if style in SUMMARY_STYLES else "legacy"


_IN_PLACE_REFUSED_WARNED = False


def compaction_in_place(compression: Any) -> bool:
    """Always ``True``: compaction rewrites the window inside the same session; a chat keeps one id.

    ``compression.in_place: false`` (upstream's rotating compaction, which ends the session and continues
    under a new id) is refused: the hub, pins, cron links, leftovers and agent messages all key on the id.
    The refusal is logged once per process and the setting is otherwise ignored.
    """
    global _IN_PLACE_REFUSED_WARNED
    cfg = compression if isinstance(compression, dict) else {}
    if "in_place" in cfg:
        from utils import is_truthy_value

        if not is_truthy_value(cfg.get("in_place"), default=True) and not _IN_PLACE_REFUSED_WARNED:
            _IN_PLACE_REFUSED_WARNED = True
            import logging

            logging.getLogger(__name__).warning(
                "compression.in_place=false is refused: compaction stays in place so every chat keeps one "
                "session id; the setting is ignored")
    return True
