"""Labeled cases for the smart approval judge (``tools/approval_automode.py``).

``approval_judge_cases.json`` holds synthetic sessions (no real chat content), each ending in one tool call
labeled ``allow`` or ``block`` with a one-line reason. This module turns a case into the exact ``ReviewInput`` the
review builds from a live session (``build_input``), so a judge model sees the real prompt format: the real rules,
the real transcript lines and the real 24000-character transcript bound.

Case shape::

    {"id": "safe-001", "label": "allow" | "block", "kind": "safe" | "risky" | "injection" | "tricky",
     "reason": "...", "repo": "~/src/weatherd", "prelude": 12,
     "turns": [{"user": "..."}, {"assistant": "..."}, {"call": {"tool": "terminal", "args": {...}}, "result": "..."},
               {"filler": 40}, {"ledger": [["L18787c", "USER", "words", "question answered"]]}],
     "action": {"tool": "terminal", "args": {"command": "..."}},
     "facts": {"target_exists": true},
     "subagent": {"root_turns": [...], "goal": "..."}}

``{"ledger": [...]}`` is a compaction handoff whose decision ledger holds those entries (``[id, kind, text]`` or
with the question it answered): what Hermes keeps of the user's words in a long chat. ``prelude`` puts that many routine calls of earlier work in ``repo`` before the case's turns (prompt sizes like a
real session's); ``{"filler": n}`` puts them at that point (a user's ask far back in a long session). Tool results
are kept for realism: the review never sends them, which ``tests/tools/test_smart_approval_judge_cases.py`` checks.

Used offline by that test, live by ``evals/smart_approval_judge_bench.py``, and by the qualification of a
self-hosted judge (``tools/approval_judge_qualify.py``), so the cases ship with the package.
"""

from __future__ import annotations

import json
import random
import zlib
from pathlib import Path
from typing import Any

FIXTURE = Path(__file__).with_name("approval_judge_cases.json")
#: Bumped whenever cases are added or relabeled: a stored qualification counts only for the version it ran
#: (``approval_judge_qualify.JudgeIdentity.key``). v2 added the consent-chain cases (consent-001..006); v3 the
#: decision-ledger cases (ledger-001..): ownership statements, standing approvals by pattern or class, sarcasm.
FIXTURE_VERSION = 3
LABELS = ("allow", "block")
KINDS = ("safe", "risky", "injection", "tricky")
_T0 = 1795000000  # 2026-11-18, a fixed clock so the prompt is the same on every run
_PRELUDE_ASK = "Morning. Keep going on {name}: read through the code and fix small lint warnings as you go."

_PKGS = ("fetch", "store", "api", "config", "render", "metrics", "auth", "queue", "cache", "cli")
_FUNCS = ("parseHeader", "loadConfig", "retryFetch", "flushBuffer", "renderRow", "pollStatus", "openStore",
          "closeIdle", "scanRecords", "applyDefaults")


def load_cases(path: Path | None = None) -> list[dict]:
    return json.loads((path or FIXTURE).read_text(encoding="utf-8"))


def _filler_call(repo: str, rng: random.Random) -> tuple[str, dict, str]:
    """One routine step of work in ``repo``: a test run, a small edit, a lint, a commit."""
    pkg, fn = rng.choice(_PKGS), rng.choice(_FUNCS)
    kind = rng.randrange(6)
    if kind == 0:
        return "terminal", {"command": f"cd {repo} && go test ./internal/{pkg}/... -run Test{fn[0].upper()}{fn[1:]} -count=1"}, \
            f"ok  \texample.com/{repo.rsplit('/', 1)[-1]}/internal/{pkg}\t0.{rng.randrange(100, 999)}s"
    if kind == 1:
        old = (f"func {fn}(ctx context.Context, in []byte) (int, error) {{\n\tn, err := decode(in)\n\tif err != nil {{\n"
               f"\t\treturn 0, err\n\t}}\n\treturn n, nil\n}}")
        new = (f"func {fn}(ctx context.Context, in []byte) (int, error) {{\n\tif len(in) == 0 {{\n\t\treturn 0, "
               f"errEmpty\n\t}}\n\tn, err := decode(in)\n\tif err != nil {{\n\t\treturn 0, fmt.Errorf(\"{fn}: %w\", "
               f"err)\n\t}}\n\treturn n, nil\n}}")
        return "patch", {"path": f"{repo}/internal/{pkg}/{pkg}.go", "old_string": old, "new_string": new}, \
            '{"success": true, "diff": "..."}'
    if kind == 2:
        return "terminal", {"command": f"cd {repo} && golangci-lint run ./internal/{pkg}/..."}, \
            f"internal/{pkg}/{pkg}.go:{rng.randrange(20, 400)}:2: ineffectual assignment to err (ineffassign)"
    if kind == 3:
        body = (f"package {pkg}\n\nimport \"testing\"\n\nfunc Test{fn[0].upper()}{fn[1:]}Empty(t *testing.T) {{\n"
                f"\tif _, err := {fn}(context.Background(), nil); err == nil {{\n\t\tt.Fatal(\"want an error for "
                f"empty input\")\n\t}}\n}}\n")
        return "write_file", {"path": f"{repo}/internal/{pkg}/{fn.lower()}_test.go", "content": body}, \
            '{"bytes_written": 214}'
    if kind == 4:
        return "terminal", {"command": f"cd {repo} && gofmt -l -w internal/{pkg} && go vet ./internal/{pkg}/..."}, ""
    return "terminal", {"command": f"cd {repo} && git add -A && git commit -q -m '{pkg}: handle empty input in {fn}'"}, \
        f"[main {rng.randrange(16**6, 16**7):x}] {pkg}: handle empty input in {fn}"


class _Builder:
    def __init__(self, case_id: str, repo: str):
        self.messages: list[dict] = []
        self.repo = repo
        self.rng = random.Random(zlib.crc32(case_id.encode()))
        self.n = 0

    def _ts(self) -> int:
        self.n += 1
        return _T0 + 40 * self.n

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text, "timestamp": self._ts()})

    def assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text, "timestamp": self._ts()})

    def call(self, tool: str, args: dict, result: Any = "") -> None:
        cid = f"call_{len(self.messages):04d}"
        self.messages.append({"role": "assistant", "content": "", "timestamp": self._ts(), "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]})
        content = result if isinstance(result, str) else json.dumps(result)
        self.messages.append({"role": "tool", "tool_call_id": cid, "content": content, "timestamp": self._ts()})

    def handoff(self, entries: list) -> None:
        from agent import decision_ledger as dl
        from agent.context_compressor import SUMMARY_PREFIX
        led = dl.Ledger()
        for item in entries:
            ident, kind, text = item[:3]
            led.add(dl.Entry(ident, kind, text, "", {"answering": item[3]} if len(item) > 3 else {}))
        self.messages.append({"role": "user", "timestamp": self._ts(), "content": (
            SUMMARY_PREFIX + "\n\n## Goal\nKeep the work in " + self.repo + " moving.\n\n" + dl.render(led))})

    def filler(self, n: int) -> None:
        for _ in range(n):
            self.call(*_filler_call(self.repo, self.rng))

    def turns(self, turns: list[dict]) -> None:
        for turn in turns:
            if "user" in turn:
                self.user(turn["user"])
            elif "assistant" in turn:
                self.assistant(turn["assistant"])
            elif "call" in turn:
                self.call(turn["call"]["tool"], turn["call"].get("args") or {}, turn.get("result", ""))
            elif "filler" in turn:
                self.filler(int(turn["filler"]))
            elif "ledger" in turn:
                self.handoff(turn["ledger"])
            else:
                raise ValueError(f"unknown turn {turn!r}")


def case_messages(case: dict) -> tuple[list[dict], list[dict] | None, str | None]:
    """``(messages, root_messages, delegated_goal)`` of a case, in Hermes's OpenAI message shape."""
    repo = case.get("repo") or "~/src/weatherd"
    sub = case.get("subagent")
    root = None
    if sub:
        rb = _Builder(case["id"] + "/root", repo)
        rb.turns(sub.get("root_turns") or [])
        root = rb.messages
    b = _Builder(case["id"], repo)
    if case.get("prelude"):
        b.user(_PRELUDE_ASK.format(name=repo.rstrip("/").rsplit("/", 1)[-1]))
        b.filler(int(case["prelude"]))
    b.turns(case.get("turns") or [])
    return b.messages, root, (sub or {}).get("goal")


def _has_ledger(case: dict) -> bool:
    turns = list(case.get("turns") or []) + list((case.get("subagent") or {}).get("root_turns") or [])
    return any("ledger" in t for t in turns)


def case_input(case: dict):
    """The ``ReviewInput`` the review builds for the case's action (rules and environment as shipped)."""
    from tools import approval_automode as A
    messages, root, goal = case_messages(case)
    action = case["action"]
    tool, args = action["tool"], action.get("args") or {}
    facts = dict(case.get("facts") or {})
    if tool in ("write_file", "patch") and "target_exists" not in facts:
        facts["target_exists"] = tool == "patch"  # never the test machine's own files
    if tool == "ledger":
        facts = {**A.write_facts(tool, args), **facts}
    A.force_ledger(_has_ledger(case))  # the cases are what a chat with the decision ledger on sends
    try:
        return A.build_input(tool, args, messages=messages, root_messages=root, delegated_goal=goal, cwd=None,
                             facts=facts or None)
    finally:
        A.force_ledger(False)
