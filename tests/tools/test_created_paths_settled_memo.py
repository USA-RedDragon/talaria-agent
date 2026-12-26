import re

from tools import created_paths as cp

REASONS = ["kept until the rollout finishes", "the work product, kept until review", "final report for the user",
           "temporarily kept", "", "in progress for now"]


class _Counting:
    def __init__(self, pattern):
        self.pattern, self.calls = pattern, 0

    def search(self, text):
        self.calls += 1
        return self.pattern.search(text)


def _row(i):
    reason = REASONS[i % len(REASONS)]
    return {"path": f"/home/u/p{i}", "decision": {"action": "keep" if i % 4 else "delete", "reason": reason,
                                                  "handed_over": i % 7 == 0}}


def _plain_settled(e):
    d = e.get("decision")
    if not isinstance(d, dict):
        return False
    if d.get("handed_over"):
        return True
    reason = d.get("reason")
    temporary = isinstance(reason, str) and bool(re.search(cp._TEMPORARY.pattern, reason, re.IGNORECASE))
    product = isinstance(reason, str) and bool(re.search(cp._WORK_PRODUCT.pattern, reason, re.IGNORECASE))
    return not (d.get("action") == "keep" and temporary and not product)


def test_settled_matches_each_reason_once_across_many_rows(monkeypatch):
    rows = [_row(i) for i in range(6000)]
    expected = [_plain_settled(e) for e in rows]
    counting = _Counting(cp._TEMPORARY)
    monkeypatch.setattr(cp, "_TEMPORARY", counting)
    cp._deferred.cache_clear()
    assert [cp.settled(e) for e in rows] == expected
    assert counting.calls <= len(REASONS)
    assert cp.settled({"decision": {"action": "keep", "reason": None}}) is True
    assert cp.settled({"decision": "keep"}) is False
