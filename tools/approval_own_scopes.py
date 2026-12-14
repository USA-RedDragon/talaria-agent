"""Kills of processes that run in a command this chat started, proven by the device's own durable records.

Hermes remembers its processes only for the life of a gateway and a transcript. A Talaria device runs every
command in a systemd scope ``talaria-cmd-<id>.scope`` and its spool records, next to the command, who started it
(chat, agent, session). The records outlive Hermes, the daemon and the subagent that ran the command, so a kill of
a process days later is proven from them: the device reports, for a PID, the scope the process is in
(``/proc/<pid>/cgroup``) and that command's recorded owner.

A scope is the chat's own when its recorded chat is this chat. Every agent of a chat, a subagent at any depth
included, shares the chat's key, so what a subagent started counts for its parent and the reverse, ended or not.
Another chat's scope is refused, as is a process in no talaria scope, a scope with no recorded owner (started
before owners were recorded; never guessed from its command text) and a device that does not answer.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("tools.approval")



def owners_of(machine, pids) -> dict | None:
    """PID -> (scope, chat, agent, session) from the device's ``process_owners`` (its spool records, read from
    /proc/<pid>/cgroup), or None when the machine is not a device that answers."""
    env = getattr(machine, "env", None)
    ask = getattr(env, "process_owners", None)
    if machine.local or not callable(ask):
        return None
    try:
        got = ask(list(pids))
    except Exception as exc:
        logger.debug("own scopes: the device did not answer: %s", exc)
        return None
    if not isinstance(got, dict):
        return None
    return {int(p): tuple(str(x or "") for x in (list(v) + ["", "", "", ""])[:4]) for p, v in got.items()}


def chat_of(agent) -> str:
    try:
        from tools import created_paths
        return created_paths.chat_key(agent)
    except Exception as exc:
        logger.debug("own scopes: no chat key: %s", exc)
        return ""


def prove(agent, machine, pids) -> tuple[set, dict]:
    """``(own, why)``: the PIDs of ``pids`` whose scope this chat started, and for each other PID the fact that
    explains why it is not proven."""
    pids = sorted({p for p in pids if p > 1})
    own: set = set()
    why: dict = {}
    if not pids:
        return own, why
    chat = chat_of(agent)
    rows = owners_of(machine, pids) if chat else None
    if rows is None:
        return own, {p: "the device could not report which command it belongs to" for p in pids}
    for p in pids:
        unit, owner_chat, _by, _session = rows.get(p, ("", "", "", ""))
        # a talaria command's scope, or a systemd unit a watched ``systemd-run`` of a command made (the device
        # adopts it and records the command's owner for it)
        what = f"its command ({unit})" if unit.startswith("talaria-cmd-") else f"its unit ({unit})"
        if not unit:
            why[p] = "it runs in no talaria command"
        elif not owner_chat:
            why[p] = f"{what} has no recorded owner, so it is not proven"
        elif owner_chat == chat:
            own.add(p)
        else:
            why[p] = f"{what} was started by another chat"
    return own, why


def fact(missing, why: dict) -> str:
    """The review's fact for PIDs that are not own."""
    head = ("PID " + ", ".join(str(p) for p in missing) + (" is" if len(missing) == 1 else " are")
            + " not a process this agent or its subagents started in this session")
    extra = "; ".join(dict.fromkeys(f"PID {p}: {why[p]}" for p in missing if p in why))
    return head + (f" ({extra})" if extra else "")
