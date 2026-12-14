"""A slash command's subcommand, declared once: name, argument hint, one-line help."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubDef:
    name: str
    args: str = ""      # what follows the word: "<pid> [reason]"; "" when it takes none
    help: str = ""      # one line, shown in completion menus and /help
    aliases: tuple[str, ...] = ()

    def usage(self) -> str:
        return f"{self.name} {self.args}".strip()


# /heartbeat's verbs: the CLI (cli_commands_mixin) and the gateway (slash_commands_goals) both
# dispatch them; the CommandDef, completer and catalog all read this.
HEARTBEAT_SUBS: tuple[SubDef, ...] = (
    SubDef("every", "<interval> <prompt>", "Re-enter this session with a prompt at an interval, when idle"),
    SubDef("status", "", "Show the heartbeat and when it fires next"),
    SubDef("pause", "", "Pause the heartbeat"),
    SubDef("resume", "", "Resume a paused heartbeat"),
    SubDef("clear", "", "Remove the heartbeat", aliases=("stop", "off")),
)
