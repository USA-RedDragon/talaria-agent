from random import Random

import pytest

from tools import approval_detection as detection
from tools import approval_parser_budget as parser


@pytest.mark.parametrize("scan", [detection._iter_shell_command_starts, detection._iter_top_level_shell_segments])
def test_boundary_scans_charge_plain_runs_without_yielding_every_character(monkeypatch, scan):
    steps = []

    def observed(*args, **kwargs):
        for step in parser._scan_shell(*args, **kwargs):
            steps.append(step)
            yield step

    monkeypatch.setattr(detection, "_scan_shell", observed)
    text = "echo " + "report/path " * 500 + "; printf done"
    with parser.parser_budget(text):
        budget = parser.active()
        initial = budget.remaining
        assert len(list(scan(text))) == 2
        assert initial - budget.remaining >= len(text)
    assert len(steps) < 50


def test_boundary_positions_and_work_limits_match_full_lexer(monkeypatch):
    def full(*args, **kwargs):
        kwargs.pop("boundaries_only", None)
        return parser._scan_shell(*args, **kwargs)

    def observe(text, limit):
        with parser.parser_budget(text):
            budget = parser.active()
            budget.remaining = limit
            results = []
            for scan in (detection._iter_shell_command_starts, detection._iter_top_level_shell_segments):
                try:
                    for value in scan(text):
                        results.append((value, budget.remaining))
                except parser.ParserBudgetExceeded:
                    results.append("exhausted")
                    break
            return results, budget.remaining

    rng = Random(521)
    parts = ["echo ", "a/b/c", "αβ", "\\;", "$(date)", "`pwd`", "# comment", "\n", " || ", " && ",
             "{ ", " ) ", "( ", "'", '"', "$", "\\", ";", "done", "\t", "${value}", " $(", " `"]
    for _ in range(300):
        text = "".join(rng.choices(parts, k=24))
        for limit in (rng.randrange(len(text) * 3), 100000):
            with monkeypatch.context() as m:
                m.setattr(detection, "_scan_shell", full)
                expected = observe(text, limit)
            assert observe(text, limit) == expected
