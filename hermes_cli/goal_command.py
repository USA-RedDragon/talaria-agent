"""The CLI's /goal semantics, shared by every goal command surface.

Adapters supply authorization and schedule the returned prompt; this module alone
parses subcommands and mutates goal state. It never changes conversation history.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from typing import Callable

from hermes_cli import goals
from hermes_cli.goal_verbs import VERB_OF_WORD, VERBS_BY_NAME

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GoalCommandResult:
    output: str
    prompt: str | None = None
    kickoff: bool = False
    clear_pending: str | None = None
    error: bool = False


def _english(key, default, **values):
    return default.format(**values)


def _status(mgr, arg, render):
    return GoalCommandResult(mgr.status_line())


def _show(mgr, arg, render):
    return GoalCommandResult(f"{mgr.status_line()}\n{mgr.render_contract()}")


def _pause(mgr, arg, render):
    state = mgr.pause(reason="user-paused")
    return GoalCommandResult(
        render("gateway.goal.paused", "⏸ Goal paused: {goal}", goal=state.goal) if state
        else render("gateway.goal.no_goal_set", "No goal set."),
        clear_pending="pause" if state else None,
    )


def _resume(mgr, arg, render):
    state = mgr.resume()
    if state is None:
        return GoalCommandResult(render("gateway.goal.no_resume", "No goal to resume."))
    return GoalCommandResult(render("gateway.goal.resumed", "▶ Goal resumed: {goal}", goal=state.goal),
                             prompt=mgr.next_continuation_prompt())


def _clear(mgr, arg, render):
    had = mgr.has_goal()
    mgr.clear()
    return GoalCommandResult(render("gateway.goal_cleared", "✓ Goal cleared.") if had else
                             render("gateway.no_active_goal", "No active goal."), clear_pending="clear")


def _unwait(mgr, arg, render):
    return GoalCommandResult("▶ Wait barrier cleared — goal loop resumes." if mgr.stop_waiting()
                             else "No wait barrier set.")


def _wait(mgr, arg):
    if not arg:
        return GoalCommandResult("Usage: /goal wait <pid> [reason]", error=True)
    tokens = arg.split(None, 1)
    try:
        pid = int(tokens[0])
    except ValueError:
        return GoalCommandResult("/goal wait: <pid> must be an integer process id.", error=True)
    reason = tokens[1].strip() if len(tokens) > 1 else ""
    mgr.wait_on(pid, reason=reason)
    suffix = f" ({reason})" if reason else ""
    return GoalCommandResult(f"⏳ Goal parked on pid {pid}{suffix}. Loop pauses until it exits.")


def _take(text):
    """The first value of *text* (a quoted string or one word) and the rest."""
    text = text.lstrip()
    if text[:1] in ("'", '"'):
        end = text.find(text[0], 1)
        if end < 0:
            raise ValueError(f"unclosed quote in {text!r}")
        return text[1:end], text[end + 1:].lstrip()
    head, _, rest = text.partition(" ")
    return head, rest.lstrip()


def _parse_time(value):
    from datetime import datetime

    try:
        return float(value)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"--newer-than wants an epoch time or ISO date, not {value!r}") from exc
    return (parsed if parsed.tzinfo else parsed.astimezone()).timestamp()


_STEP_FLAGS = {"--blocks-edits": "blocks_edits", "--done-when": "done_when", "--rule": "rule",
               "--newer-than": "newer_than"}
_STEP_USAGE = ("Usage: /goal step [list | add [--blocks-edits <glob,glob>] [--done-when <artifact path>] "
               "[--newer-than <time>] [--rule <text>] <text> | done <N> | reopen <N> | remove <N>]")


def _step_add(mgr, arg):
    opts, rest = {}, arg
    while rest.startswith("--"):
        flag, rest = _take(rest)
        if flag not in _STEP_FLAGS:
            raise ValueError(f"unknown option {flag} ({', '.join(_STEP_FLAGS)})")
        value, rest = _take(rest)
        opts[_STEP_FLAGS[flag]] = value
    text = rest.strip().strip('"')
    globs = [g.strip() for g in opts.get("blocks_edits", "").split(",") if g.strip()]
    step = mgr.add_step(text, blocks_edits=globs, rule=opts.get("rule", ""), done_when=opts.get("done_when", ""),
                        newer_than=_parse_time(opts["newer_than"]) if opts.get("newer_than") else 0.0)
    out = f"✓ Step {step.id} added: {step.text}"
    gate = next((g for g in mgr.state.edit_gates() if (g.condition or {}).get("step") == step.id), None)
    if gate is not None:
        out += (f"\n⚿ Edit gate {gate.gate_id}: patch and write_file under {', '.join(gate.paths)} are refused "
                f"until step {step.id} is done.")
    if step.done_when:
        out += f"\nDone when {step.done_when} exists and is newer than now; or type /goal step done {step.id}."
    return GoalCommandResult(out)


def _step(mgr, arg, authorize_gate):
    if not arg or arg.lower() == "list":
        return GoalCommandResult(mgr.render_plan())
    verb, rest = _take(arg)
    verb = verb.lower()
    if verb not in ("add", "done", "reopen", "remove", "rm") or not rest:
        return GoalCommandResult(_STEP_USAGE, error=True)
    # Marking a step done lifts its edit gate, so it takes the same authorization as adding a gate.
    if (denial := authorize_gate()):
        return GoalCommandResult(denial, error=True)
    try:
        if verb == "add":
            return _step_add(mgr, rest)
        n = int(rest.split()[0])
        if verb == "done":
            step = mgr.mark_step_done(n)
            return GoalCommandResult(f"✓ Step {step.id} done (marked by you): {step.text}")
        if verb == "reopen":
            step = mgr.reopen_step(n)
            return GoalCommandResult(f"↺ Step {step.id} reopened: {step.text}")
        step = mgr.remove_step(n)
        return GoalCommandResult(f"✓ Step removed: {step.text}")
    except (RuntimeError, ValueError, IndexError) as exc:
        return GoalCommandResult(f"/goal step {verb}: {exc}", error=True)


_ALLOW_USAGE = "Usage: /goal allow [once [G<n>] | goal [G<n>] | path <path or glob> | clear]"


def _allow(mgr, arg, authorize_gate):
    if not arg or arg.lower() == "list":
        return GoalCommandResult(mgr.render_plan())
    verb, rest = _take(arg)
    verb = verb.lower()
    if verb not in ("once", "goal", "path", "clear") or (verb == "path" and not rest):
        return GoalCommandResult(_ALLOW_USAGE, error=True)
    if (denial := authorize_gate()):
        return GoalCommandResult(denial, error=True)
    try:
        if verb == "clear":
            n = mgr.clear_overrides()
            return GoalCommandResult(f"✓ Cleared {n} edit override{'s' if n != 1 else ''}.")
        if verb == "path":
            path, _ = _take(rest)
            mgr.allow_edits("path", path=path)
            return GoalCommandResult(f"✓ Edits to {path} are allowed from now on in this chat, past every edit gate.")
        gate_id = rest.split()[0] if rest else ""
        mgr.allow_edits(verb, gate_id=gate_id)
        which = f"edit gate {gate_id.upper()}" if gate_id else "the edit gates"
        return GoalCommandResult(f"✓ The next edit {which} would refuse is allowed." if verb == "once"
                                 else f"✓ Edits are allowed past {which} until this goal ends.")
    except (RuntimeError, ValueError, IndexError) as exc:
        return GoalCommandResult(f"/goal allow {verb}: {exc}", error=True)


def _style(mgr, arg):
    if not arg:
        return GoalCommandResult(f"Continuation style: {mgr.continuation_style()}. "
                                 "Usage: /goal style [evidence | classic | default]")
    state = mgr.set_continuation_style(arg.split()[0])
    shown = state.continuation_style or f"default ({mgr.continuation_style()})"
    return GoalCommandResult(f"✓ Continuation style for this goal: {shown}.")


def _gate_add_edit(mgr, arg):
    """``edit <globs> step_done <N> [rule]``."""
    globs, rest = _take(arg)
    kind, rest = _take(rest)
    number, rest = _take(rest)
    if kind.lower() != "step_done" or not number.isdigit():
        raise ValueError('usage: /goal gate add edit "<glob,glob>" step_done <N> ["rule text"]')
    rule = rest.strip()
    if rule[:1] in ("'", '"'):
        rule, _ = _take(rule)
    gate = mgr.add_edit_gate([g for g in globs.split(",")], int(number), rule)
    return GoalCommandResult(f"⚿ Edit gate {gate.gate_id} added: patch and write_file under {', '.join(gate.paths)} "
                             f"are refused until step {number} is done.")


def _gate_add(mgr, arg):
    if arg.split(None, 1)[0].lower() == "edit" and len(arg.split()) > 1:
        return _gate_add_edit(mgr, arg.split(None, 1)[1])
    gate = mgr.add_gate(arg)
    return GoalCommandResult(f"⚿ Gate added: $ {gate.command} "
                             f"({gate.max_retries} retries, {gate.timeout_seconds}s timeout). "
                             "It must pass before the goal can complete.")


def _gate_remove(mgr, arg):
    return GoalCommandResult(f"✓ Gate removed: $ {mgr.remove_gate(int(arg))}")


def _gate_clear(mgr, arg):
    count = mgr.clear_gates()
    return GoalCommandResult(f"✓ Cleared {count} gate{'s' if count != 1 else ''}.")


_GATE_HANDLERS = {"add": _gate_add, "remove": _gate_remove, "rm": _gate_remove, "clear": _gate_clear}


@dataclass(frozen=True)
class _Ctx:
    """What a verb handler may need beyond the manager and its argument text."""
    authorize_gate: Callable[[], str | None]
    render: Callable
    last_user_message: object = None
    progress: Callable[[str], None] | None = None
    mid_run: bool = False


# Every verb's handler, keyed by the canonical name in goal_verbs.GOAL_VERBS (the one declaration of
# /goal's verbs: completer, catalog, help and the mid-run control set derive from it).
# Signature: handler(mgr, rest, ctx) -> GoalCommandResult.
VERB_HANDLERS: dict[str, Callable] = {
    "status": lambda mgr, rest, ctx: _status(mgr, rest, ctx.render),
    "show": lambda mgr, rest, ctx: _show(mgr, rest, ctx.render),
    "pause": lambda mgr, rest, ctx: _pause(mgr, rest, ctx.render),
    "resume": lambda mgr, rest, ctx: _resume(mgr, rest, ctx.render),
    "clear": lambda mgr, rest, ctx: _clear(mgr, rest, ctx.render),
    "unwait": lambda mgr, rest, ctx: _unwait(mgr, rest, ctx.render),
    "wait": lambda mgr, rest, ctx: _wait(mgr, rest),
    "gate": lambda mgr, rest, ctx: _gate(mgr, rest, ctx.authorize_gate),
    "step": lambda mgr, rest, ctx: _step(mgr, rest, ctx.authorize_gate),
    "allow": lambda mgr, rest, ctx: _allow(mgr, rest, ctx.authorize_gate),
    "style": lambda mgr, rest, ctx: _style(mgr, rest),
    "--": lambda mgr, rest, ctx: _set(mgr, rest, drafting=False, last_user_message=ctx.last_user_message,
                                       render=ctx.render, progress=ctx.progress, mid_run=ctx.mid_run),
    "draft": lambda mgr, rest, ctx: _set(mgr, rest, drafting=True, last_user_message=ctx.last_user_message,
                                          render=ctx.render, progress=ctx.progress, mid_run=ctx.mid_run),
}
# A bare word that is a whole-argument command (`/goal`, `/goal stop`) -> canonical verb.
_EXACT_WORDS = {"": VERBS_BY_NAME["status"], **{w: v for w, v in VERB_OF_WORD.items() if v.kind in ("bare", "exact")}}
# First words that make a command goal control (the gateway busy path dispatches these).
_CONTROL_FIRST_WORDS = frozenset(w for w, v in VERB_OF_WORD.items() if v.kind in ("bare", "args"))


def _bare_control(mgr, verb, rest, ctx):
    result = VERB_HANDLERS[verb.name](mgr, "", ctx)
    return replace(result, output=result.output + (
        f"\n(ignored {rest!r}: a control command never sets goal text — use /goal -- <text> "
        "when the goal really starts with a control word.)"))


def _gate(mgr, arg, authorize_gate):
    if not arg or arg.lower() == "list":
        return GoalCommandResult(mgr.render_gates())
    tokens = arg.split(None, 1)
    verb, rest = tokens[0].lower(), tokens[1].strip() if len(tokens) > 1 else ""
    handler = _GATE_HANDLERS.get(verb)
    if handler is None or (verb == "clear" and rest) or (verb != "clear" and not rest):
        return GoalCommandResult("Usage: /goal gate [list | add <command> | add edit <globs> step_done <N> [rule] | "
                                 "remove <N> | clear]", error=True)
    # Gates run shell commands without a later approval. The adapter must explicitly
    # authorize creation; recovery commands remain available to non-admin senders.
    if verb == "add" and (denial := authorize_gate()):
        return GoalCommandResult(denial, error=True)
    try:
        return handler(mgr, rest)
    except (RuntimeError, ValueError, IndexError) as exc:
        operation = "remove" if verb == "rm" else verb
        return GoalCommandResult(f"/goal gate {operation}: {exc}", error=True)


def _set(mgr, arg, *, drafting, last_user_message, render, progress, mid_run=False):
    if drafting:
        if not arg:
            return GoalCommandResult("Usage: /goal draft <objective in plain language>", error=True)
        if progress is not None:
            progress("Drafting completion contract…")
        try:
            contract = goals.draft_contract(arg)
        except Exception as exc:
            logger.debug("goal draft failed: %s", exc)
            contract = None
        headline = arg
    else:
        headline, contract = goals.parse_contract(arg)
        contract = contract if not contract.is_empty() else None
    previous = mgr.state.goal if mgr.has_goal() else ""
    state = mgr.set(headline or arg, contract=contract, start_after_turn=mid_run)
    if state.capped:
        output = render("gateway.goal.set", "⊙ Goal set ({budget}-turn budget): {goal}",
                        budget=state.max_turns, goal=state.goal)
    else:
        output = render("gateway.goal.set_uncapped", "⊙ Goal set (no turn limit): {goal}", goal=state.goal)
    if previous and previous != state.goal:
        output += f"\n(replaced the previous goal)\n  was: {previous}"
    if state.has_contract():
        label = "Drafted completion contract:" if drafting else "Completion contract:"
        output += f"\n{label}\n{state.contract.render_block()}"
    if drafting:
        output += ("\nTighten any field by re-setting the goal with inline lines "
                   "(e.g. verify: <command>), then /goal resume. Use /goal show to review."
                   if state.has_contract() else
                   "\nCouldn't draft a contract (aux model unavailable) — running as a "
                   "free-form goal. The per-turn judge still applies.")
    else:
        against = " against the contract above" if state.has_contract() else ""
        output += (f"\nAfter each turn, a judge model checks if the goal is done{against}. "
                   "Hermes keeps working until it is, you pause/clear it, "
                   + ("or the budget is exhausted" if state.capped else "or it stops making progress")
                   + ". Use /goal status, /goal show, /goal pause, /goal resume, /goal clear.")
    if mid_run:
        # The running turn is not interrupted and no second turn races it: the goal's own first turn
        # starts when that turn ends (the post-turn hook takes ``start_after_turn``).
        return GoalCommandResult(output + "\n(A turn is running: it is told about the new goal now, and the "
                                 "goal's own turn starts when it ends.)")
    return GoalCommandResult(output, goals.goal_kick_prompt(state.goal, last_user_message), kickoff=True)


def is_goal_control(arg: str) -> bool:
    """Whether this command controls an existing goal rather than replacing it."""
    normalized = arg.strip().lower()
    first = normalized.split(None, 1)[0] if normalized else ""
    return normalized in _EXACT_WORDS or first in _CONTROL_FIRST_WORDS


def dispatch_goal_command(
    mgr: goals.GoalManager, arg: str, *, authorize_gate: Callable[[], str | None],
    last_user_message=None, render: Callable = _english,
    progress: Callable[[str], None] | None = None, mid_run: bool = False,
) -> GoalCommandResult:
    """Apply one command. ``authorize_gate`` returns a denial or None (explicit approval). ``mid_run``:
    a turn is running, so a new goal is recorded but its kickoff prompt is left to the turn's end.

    Synchronous like GoalManager: async adapters run this off-loop with copied
    ContextVars so draft credentials and persisted I/O stay in the caller's profile.
    """
    arg = arg.strip()
    tokens = arg.split(None, 1)
    word = tokens[0].lower() if tokens else ""
    rest = tokens[1].strip() if len(tokens) > 1 else ""
    ctx = _Ctx(authorize_gate, render, last_user_message, progress, mid_run)
    prefix = "Invalid goal"
    try:
        if (exact := _EXACT_WORDS.get(arg.lower())) is not None:
            return VERB_HANDLERS[exact.name](mgr, "", ctx)
        verb = VERB_OF_WORD.get(word)
        if verb is not None and verb.kind == "bare":
            return _bare_control(mgr, verb, rest, ctx)
        if verb is not None and verb.kind == "args":
            prefix = f"/goal {verb.name}"
            return VERB_HANDLERS[verb.name](mgr, rest, ctx)
        if verb is not None and verb.kind == "text":
            # `-- <text>` is verbatim goal text for goals that start with a control word
            # (`/goal -- pause the cron`); `draft <text>` drafts a contract first.
            return VERB_HANDLERS[verb.name](mgr, rest, ctx)
        return _set(mgr, arg, drafting=False, last_user_message=last_user_message,
                    render=render, progress=progress, mid_run=mid_run)
    except (RuntimeError, ValueError, IndexError) as exc:
        output = (render("gateway.goal.invalid", "Invalid goal: {error}", error=str(exc))
                  if prefix == "Invalid goal" else f"{prefix}: {exc}")
        return GoalCommandResult(output, error=True)
