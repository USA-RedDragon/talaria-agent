"""Run a synthetic session through a real compaction and score what the next turn still knows.

The session is stored in a real session store, compacted by the real ``AIAgent._compress_context`` with the
production compression settings, and then a fresh agent (the gateway builds one per message) runs the next turn
against a mocked chat client. The request that client receives is the context the model would see: every fact
is looked up there, never in an internal structure.

The summary model is the only part that is not code. It is replaced by one of:

- ``floor``: a summarizer that returns valid headings and no facts at all. What survives this is what Hermes
  carries by code, whatever the model writes (the facts the platform says must not depend on the summarizer).
- ``recorded``: the reply the real summary model gave for this fixture, replayed from ``recordings/``. Record
  or refresh with ``HERMES_COMPACTION_EVAL_RECORD=<namespace>/<pod>``: each summary call then runs inside that
  Hermes pod on its production summary route (``podcall.py``; route per session in ``Session.summary_route``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import MagicMock, patch

from tests.agent.compaction_eval.sessions import SESSIONS, Fact, Session

RECORDINGS = Path(__file__).parent / "recordings"
SID = "20260301_000000_evalchat"

# Kittykat's and Jacob's compression block (apps/hermes*/resources/app/values.yaml), minus routes.
PRODUCTION_COMPRESSION = {
    "summary_style": "compact", "decision_ledger_chars": 6000, "keep_last_skill_chars": 20000,
    "restore_budget_chars": 100000, "pin_user_rules_chars": 8000, "proactive_prune_tokens": 100000,
    "threshold": 0.80,
}

FLOOR_SUMMARY = (
    "## 1. Primary Request and Intent\nThe user asked for work on the repository; continue the task where it "
    "stopped and keep following the instructions given.\n"
    "## 2. Key Facts\n- Work is in progress in the repository.\n- Tools were used to inspect files and logs.\n"
    "## 3. Current Work and Next Step\nContinue the current work and report results to the user when done."
)


@dataclass
class Result:
    session: str
    mode: str
    tokens_before: list[int] = field(default_factory=list)
    tokens_after: list[int] = field(default_factory=list)
    kept: dict[str, bool] = field(default_factory=dict)
    categories: dict[str, str] = field(default_factory=dict)
    session_ids: list[str] = field(default_factory=list)
    path: str = "agent"
    stored: list[dict[str, Any]] = field(default_factory=list)
    authorship_violations: list[str] = field(default_factory=list)
    resent: list[str] = field(default_factory=list)
    summary_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def score(self) -> float:
        return sum(self.kept.values()) / max(1, len(self.kept))

    def lost(self) -> list[str]:
        return [k for k, v in self.kept.items() if not v]

    def line(self) -> str:
        return (f"{self.session:<16} {self.mode:<9} {self.path:<8} facts {sum(self.kept.values())}/{len(self.kept)} "
                f"({100 * self.score:.0f}%) tokens {self.tokens_before}->{self.tokens_after} "
                f"authorship_violations={len(self.authorship_violations)} resent={len(self.resent)} "
                f"lost={self.lost()}")


# ---------------------------------------------------------------------------------------------- summarizer


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{m.get('role')}]\n{m.get('content') if isinstance(m.get('content'), str) else json.dumps(m.get('content'))}"
                       for m in messages)


def _reply(text: str) -> Any:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = text
    response.choices[0].message.reasoning_content = None
    response.usage = None
    return response


def _recording_path(session: str, key: str) -> Path:
    return RECORDINGS / session / f"{key}.json"


_PART_RE = re.compile(r"This is part (\d+) of (\d+) \(")


def _ask_live(target: str, messages: list[dict[str, Any]], route: dict[str, str]) -> str:
    """One summary call on the production route, run inside a Hermes pod (local passes only, never in CI):
    *target* is ``<namespace>/<pod>``; the pod's own ``call_llm('compression')`` answers with its configured
    providers, so the reply comes from the real summary model and no key leaves the pod."""
    import base64

    namespace, pod = target.split("/", 1)
    script = base64.b64encode((Path(__file__).parent / "podcall.py").read_bytes()).decode()
    runner = ('import os,site,base64; os.environ.get("HERMES_SITE") and site.addsitedir(os.environ["HERMES_SITE"]); '
              'exec(base64.b64decode(os.environ["S"]))')
    cmd = ["kubectl", "-n", namespace, "exec", "-i", pod, "-c", "gateway", "--", "env", f"S={script}", "sh", "-c",
           f"cd /opt/hermes && /opt/hermes/.venv/bin/python -P -c '{runner}'"]
    payload = json.dumps({"messages": messages, **route})
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=1200, check=False)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"live summary call failed ({proc.returncode}): {proc.stderr[-300:]}")
    reply = json.loads(lines[-1])["reply"]
    if not reply.strip():
        raise RuntimeError("live summary call returned nothing")
    return reply


class Summarizer:
    """Stands in for ``call_llm`` at the summary call; records every call it answers."""

    def __init__(self, session: str, mode: str):
        self.session, self.mode, self.calls, self.compactions = session, mode, [], 1
        # HERMES_COMPACTION_EVAL_RECORD=<namespace>/<pod>: record the real summary model's replies through that pod.
        self.record_model = os.environ.get("HERMES_COMPACTION_EVAL_RECORD", "")
        self.route: dict[str, str] = {}
        self._lock = threading.Lock()
        self._seen: dict[str, int] = {}

    def next_compaction(self) -> None:
        self.compactions += 1

    def _key(self, prompt: str) -> str:
        """A call's stable name: chunk digests run concurrently, so call order is not stable, but each digest
        names its part (``part 3 of 9``); the merge and the final summary do not."""
        part = _PART_RE.search(prompt)
        kind = f"digest{part.group(1)}of{part.group(2)}" if part else "summary"
        with self._lock:
            base = f"{self.compactions}.{kind}"
            self._seen[base] = self._seen.get(base, 0) + 1
            return base if self._seen[base] == 1 else f"{base}.{self._seen[base]}"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or []
        prompt = _prompt_text(messages)
        key = self._key(prompt)
        call = {"key": key, "task": kwargs.get("task") or (args[0] if args else None),
                "provider": kwargs.get("provider"), "model": kwargs.get("model"), "prompt_chars": len(prompt),
                "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16]}
        with self._lock:
            self.calls.append(call)
        if self.mode == "floor":
            return _reply(FLOOR_SUMMARY)
        path = _recording_path(self.session, key)
        if self.record_model:
            text = _ask_live(self.record_model, messages, self.route)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"route": self.route, "prompt_sha": call["prompt_sha"],
                                        "prompt_chars": len(prompt), "reply": text}, indent=1) + "\n")
            return _reply(text)
        data = json.loads(path.read_text())
        call["recorded_prompt_sha"] = data.get("prompt_sha")
        return _reply(data["reply"])


# ---------------------------------------------------------------------------------------------- the run


def _store(db: Any, rows: list[dict[str, Any]]) -> None:
    from tests.fixtures.legacy_seed import append_message

    for m in rows:
        append_message(db, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                       tool_call_id=m.get("tool_call_id"), display_metadata=m.get("display_metadata"),
                       timestamp=m.get("timestamp"))


def _agent(db: Any, session: Session, config: dict[str, Any]) -> Any:
    from run_agent import AIAgent

    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}), \
            patch("hermes_cli.config.load_config_readonly", return_value=json.loads(json.dumps(config))), \
            patch("model_tools.get_tool_definitions", return_value=[]), \
            patch("model_tools.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model=session.model,
                        quiet_mode=True, persistence=db, session_id=SID, skip_context_files=True, skip_memory=True)
    agent.compression_in_place = True
    return agent


def _next_request(db: Any, session: Session, config: dict[str, Any]) -> list[dict[str, Any]]:
    from tests.fixtures.storage_read import conversation

    agent = _agent(db, session, config)
    agent.client = MagicMock()
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Continuing.", tool_calls=None),
                                 finish_reason="stop")],
        model=session.model, usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    agent.run_conversation("What is the next step?", conversation_history=conversation(db, SID))
    return agent.client.chat.completions.create.call_args.kwargs["messages"]


@contextlib.contextmanager
def _environment(tmp: Path, session: Session, summarizer: Summarizer) -> Iterator[None]:
    from agent import compaction_workstate as ws
    from agent import decision_ledger as dl

    goal = None
    if session.goal:
        from hermes_cli.goals import GoalState

        goal = GoalState.from_json(json.dumps(session.goal))
    with patch("agent.context_compressor.get_model_context_length", return_value=session.window), \
            patch("agent.model_metadata.get_model_context_length", return_value=session.window), \
            patch("agent.context_compressor.call_llm", side_effect=summarizer), \
            patch.object(dl, "archive_dir", return_value=tmp / "ledger-archive"), \
            patch.object(ws, "_running_processes", return_value=[]), \
            patch.object(ws, "_open_subagents", return_value=list(session.running_subagents)), \
            patch("hermes_cli.goals.load_goal", return_value=goal):
        yield


def _compact(db: Any, session: Session, config: dict[str, Any], result: Result, manual: bool = False) -> None:
    from agent.model_metadata import estimate_messages_tokens_rough as est
    from tests.fixtures.storage_read import conversation

    agent = _agent(db, session, config)
    if session.todos:
        from tools.todo_durable import transact

        transact(db, SID, agent._todo_store, lambda s: s.write(session.todos))
    history = conversation(db, SID)
    tokens = est(history)
    if manual:
        from agent.conversation_compression_manual import CompressRequest, compress_now

        compressed = compress_now(agent, history, CompressRequest(), task_id="t").after_messages
    else:
        compressed, _prompt = agent._compress_context(history, None, approx_tokens=tokens, task_id="t", force=True)
    result.tokens_before.append(tokens)
    result.tokens_after.append(est(compressed))
    result.session_ids.append(agent.session_id)


class _Policy:
    safe_mode = False

    def __init__(self, config: dict[str, Any]):
        self._config = config

    def config(self, authority: Any) -> dict[str, Any]:
        return self._config


def _compact_gateway(db: Any, session: Session, config: dict[str, Any], result: Result) -> None:
    """The hub's ``/compress``: ``session.mutate compress`` prepares in the gateway and commits in the store."""
    import asyncio

    from agent.model_metadata import estimate_messages_tokens_rough as est
    from gateway import session_policy
    from gateway.session_mutation_compress import prepare_compress
    from persistence.sqlite.authority import _mutation_publish as commit
    from tests.fixtures.storage_read import conversation

    if session.todos:
        from tools.todo_durable import transact
        from tools.todo_tool import TodoStore

        transact(db, SID, TodoStore(), lambda s: s.write(session.todos))
    before = conversation(db, SID)
    runtime = {"base_url": "https://openrouter.ai/api/v1", "api_key": "test-key", "provider": "openrouter",
               "api_mode": "chat_completions"}
    runner = SimpleNamespace(_resolve_session_agent_runtime=lambda source, session_key: (session.model, runtime),
                             _cached_agent_for=lambda route: None)
    authority = SimpleNamespace(persistence=db, runner=runner, profile_id="default")
    live = SimpleNamespace(source=SimpleNamespace(platform="cli"), route="route-1")
    prepared = {"snapshot": {"receipt": {"policy": {"source": "cli", "model": session.model, "cwd": None}},
                             "target": SID}}
    with patch.object(session_policy, "restore_policy", return_value=_Policy(json.loads(json.dumps(config)))), \
            patch.object(session_policy, "policy_scope", lambda *a, **k: contextlib.nullcontext()):
        prepared = asyncio.run(prepare_compress(authority, live, {}, prepared))
    holder = db._bound_store().holder()
    with patch.object(commit, "validate_prepared", return_value=prepared["snapshot"]):
        holder._execute_write(lambda conn: commit.compress_in_transaction(holder, conn, SID, {}, prepared))
    result.tokens_before.append(est(before))
    result.tokens_after.append(est(prepared["messages"]))
    result.session_ids.append(SID)


def run(name: str, mode: str, tmp: Path, compression: dict[str, Any] | None = None, path: str = "agent") -> Result:
    from tests.fixtures.legacy_seed import create_session, owner_store

    session = SESSIONS[name]()
    config = {"compression": dict(compression or PRODUCTION_COMPRESSION)}
    result = Result(session=name, mode=mode, path=path)
    summarizer = Summarizer(name, mode)
    summarizer.route = dict(session.summary_route)
    db = owner_store(tmp)
    try:
        create_session(db, SID, "cli", model=session.model)
        _store(db, session.messages)
        facts = list(session.facts)
        compact = {"gateway": _compact_gateway,
                   "manual": lambda *a: _compact(*a, manual=True)}.get(path, _compact)
        with _environment(tmp, session, summarizer):
            compact(db, session, config, result)
            if session.phase2 is not None:
                rows, more = session.phase2()
                _store(db, rows)
                facts += more
                summarizer.next_compaction()
                compact(db, session, config, result)
            from tests.fixtures.storage_read import conversation

            result.stored = conversation(db, SID)
            request = _next_request(db, session, config)
        if os.environ.get("HERMES_COMPACTION_EVAL_DUMP"):
            Path(os.environ["HERMES_COMPACTION_EVAL_DUMP"]).write_text(json.dumps(request, indent=1))
        score(request, session, facts, result)
    finally:
        db.close()
    result.summary_calls = summarizer.calls
    return result


# ---------------------------------------------------------------------------------------------- scoring


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else json.dumps(content)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\\n", " ").replace('\\"', '"')).lower()


def score(request: list[dict[str, Any]], session: Session, facts: list[Fact], result: Result) -> None:
    rows = [(m.get("role"), _text(m.get("content")) + "".join(
        tc["function"]["arguments"] for tc in m.get("tool_calls") or [])) for m in request]
    whole = _norm("\n".join(t for _, t in rows))
    for fact in facts:
        result.kept[fact.id] = all(_norm(p) in whole for p in fact.probes)
        result.categories[fact.id] = fact.category
    # Authorship: a machine- or peer-written text is never shown as the user's own words. It may appear inside
    # a row Hermes marks as not the user's (a notice, the summary's claims section), never as a typed message in
    # the summary's user-message section or the ledger's user entries.
    for role, text in rows:
        low = _norm(text)
        for machine in session.machine_texts:
            m = _norm(machine)
            if m not in low:
                continue
            for section in _user_sections(text):
                if m in _norm(section):
                    result.authorship_violations.append(f"{machine!r} listed as the user's words")
    # Nothing old comes back as new: an old request is never a standalone user turn after the summary (the
    # protected head before it keeps the first request in its own place), and the user's last request (still
    # pending) is still there.
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, SUMMARY_PREFIX

    first_after = next((i + 1 for i, m in enumerate(request)
                        if m.get(COMPRESSED_SUMMARY_METADATA_KEY) or SUMMARY_PREFIX[:40] in _text(m.get("content"))),
                       0)
    for i, (role, text) in enumerate(rows):
        if role != "user" or i < first_after:
            continue
        stripped = text.strip()
        for old in session.old_requests:
            if stripped == old.strip():
                result.resent.append(f"old request re-sent as a user turn at row {i}: {old[:60]!r}")
    if session.last_request and _norm(session.last_request) not in whole:
        result.resent.append("the user's last request is missing")


_USER_SECTION_RE = re.compile(r"## \d\. All User Messages\n(.*?)(?=\n## |\Z)", re.DOTALL)


def _user_sections(text: str) -> list[str]:
    return _USER_SECTION_RE.findall(text)
