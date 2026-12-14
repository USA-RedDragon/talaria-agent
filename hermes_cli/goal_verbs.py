"""The one declaration of /goal's verbs (dependency-free, so the command registry can import it).

Everything that lists or routes a /goal verb derives from ``GOAL_VERBS``: the dispatcher
(``goal_command.VERB_HANDLERS`` must cover it exactly), the mid-run control set
(``goal_command.is_goal_control``), the CLI completer and the gateway's ``commands.catalog``
(through the ``/goal`` CommandDef's ``sub_defs``), and /help. Add a verb here and give it a handler.
"""
from __future__ import annotations

from dataclasses import dataclass

from hermes_cli.subdefs import SubDef

# kind: "bare"  non-destructive control word; trailing words are ignored (``/goal resume last goal``)
#       "exact" control only as the whole argument (``/goal clear``); with words it is goal text
#       "args"  control word that takes arguments (gate, step, ...)
#       "text"  sets goal text (``-- <text>``, ``draft <text>``)


@dataclass(frozen=True)
class GoalVerb(SubDef):
    kind: str = "args"


GOAL_VERBS: tuple[GoalVerb, ...] = (
    GoalVerb("--", "<text>", "Set a goal whose text starts with a control word", kind="text"),
    GoalVerb("draft", "<text>", "Draft a completion contract from plain language, then set it", kind="text"),
    GoalVerb("show", "", "Show the goal and its completion contract", kind="bare"),
    GoalVerb("status", "", "Show the goal's state and turn count", kind="bare"),
    GoalVerb("pause", "", "Pause the goal loop", kind="bare"),
    GoalVerb("resume", "", "Resume a paused goal and continue it", kind="bare",
             aliases=("continue", "unpause")),
    GoalVerb("clear", "", "Clear the goal", kind="exact", aliases=("stop", "done")),
    GoalVerb("wait", "<pid> [reason]", "Park the goal loop until a process exits", kind="args"),
    GoalVerb("unwait", "", "Clear the wait barrier", kind="bare"),
    GoalVerb("gate", "[list | add <command> | add edit <globs> step_done <N> [rule] | remove <N> | clear]",
             "Quality gates that must pass before the goal can complete", kind="args"),
    GoalVerb("step", "[list | add [--blocks-edits <globs>] [--done-when <path>] [--newer-than <time>] "
                     "[--rule <text>] <text> | done <N> | reopen <N> | remove <N>]",
             "The goal's step plan, and the edit gates steps can hold", kind="args"),
    GoalVerb("allow", "[once [G<n>] | goal [G<n>] | path <glob> | clear]",
             "Let edits past an edit gate: once, for this goal, or for a path", kind="args"),
    GoalVerb("style", "[evidence | classic | default]", "How continuation prompts are written", kind="args"),
)

VERBS_BY_NAME: dict[str, GoalVerb] = {v.name: v for v in GOAL_VERBS}
# Every word (verb or alias) -> its canonical verb.
VERB_OF_WORD: dict[str, GoalVerb] = {w: v for v in GOAL_VERBS for w in (v.name, *v.aliases)}
