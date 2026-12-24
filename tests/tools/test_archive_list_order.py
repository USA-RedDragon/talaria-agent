"""The archive list a compaction appends to its summary is ordered by what the archives are, not by the second
each was written in: a prune whose writes straddle a second boundary lists the same archives in the same order
(test_compaction_one_path failed whenever automatic compaction and /compress wrote in different seconds)."""

from __future__ import annotations

import re
from unittest.mock import patch

from tools import tool_result_storage as trs

_IDS = ["terminal_b084571a", "read_file_4c875176", "read_file_05d6a43e", "terminal_46ec050e"]


def _names(stamps: list[str]) -> set[str]:
    return {f"cache/pruned/sess_{stamp}_{tid}.json" for stamp, tid in zip(stamps, _IDS)}


def _listed(text: str) -> list[str]:
    """The listed archives' names without their write stamps, in list order."""
    return [re.sub(r"_\d{8}T\d{6}Z_", "_", line.rsplit("/", 1)[-1])
            for line in text.splitlines() if line.startswith("- ")]


def test_order_does_not_depend_on_the_write_second(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch.object(trs, "_archive_backend", return_value="local"):
        same = trs.archive_list_for_summary(_names(["20260301T000000Z"] * 4), [])
        split = trs.archive_list_for_summary(
            _names(["20260301T000001Z", "20260301T000000Z", "20260301T000001Z", "20260301T000000Z"]), [])
    assert _listed(same) == ["sess_read_file_05d6a43e.json", "sess_read_file_4c875176.json",
                             "sess_terminal_46ec050e.json", "sess_terminal_b084571a.json"]
    assert _listed(split) == _listed(same)
