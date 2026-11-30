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
