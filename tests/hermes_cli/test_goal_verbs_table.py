"""/goal's verbs are declared once (hermes_cli/goal_verbs.GOAL_VERBS); every consumer derives from it."""
from types import SimpleNamespace

import pytest

from hermes_cli import goal_command
from hermes_cli.commands import (
    COMMAND_REGISTRY,
    SUBCOMMANDS,
    command_subcommand_catalog,
    gateway_help_lines,
    resolve_command,
)
from hermes_cli.goal_verbs import GOAL_VERBS


def _goal():
    return resolve_command("goal")


def test_every_declared_verb_has_a_handler_and_every_handler_is_declared():
    declared = {v.name for v in GOAL_VERBS}
    assert declared == set(goal_command.VERB_HANDLERS)


def test_completer_subcommands_are_the_table():
    assert SUBCOMMANDS["/goal"] == [v.name for v in GOAL_VERBS]
    assert tuple(_goal().subcommands) == tuple(v.name for v in GOAL_VERBS)


def test_catalog_carries_args_and_help_for_each_verb():
    subs = command_subcommand_catalog()["/goal"]
    assert [s["name"] for s in subs] == [v.name for v in GOAL_VERBS]
    for s, v in zip(subs, GOAL_VERBS):
        assert s["args"] == v.args and s["help"] == v.help and s["help"].strip()
        assert list(s.get("aliases", [])) == list(v.aliases)


def test_args_hint_and_gateway_help_list_every_verb():
    hint = _goal().args_hint
    help_line = next(line for line in gateway_help_lines() if line.startswith("`/goal"))
    for v in GOAL_VERBS:
        assert v.name in hint, v.name
        assert v.name in help_line, v.name


@pytest.mark.parametrize("verb", GOAL_VERBS, ids=lambda v: v.name)
def test_dispatchable_verbs_route_to_their_handler(verb, monkeypatch):
    called = []
    monkeypatch.setitem(goal_command.VERB_HANDLERS, verb.name,
                        lambda *a, **k: called.append(verb.name) or goal_command.GoalCommandResult("ok"))
    mgr = SimpleNamespace()
    for word in (verb.name, *verb.aliases):
        called.clear()
        goal_command.dispatch_goal_command(mgr, f"{word} x" if verb.kind != "exact" else word,
                                           authorize_gate=lambda: None)
        assert called == [verb.name], word


@pytest.mark.parametrize("verb", GOAL_VERBS, ids=lambda v: v.name)
def test_mid_run_control_set_is_derived_from_the_table(verb):
    expected = verb.kind in ("bare", "args")
    assert goal_command.is_goal_control(f"{verb.name} x") is expected
    for alias in verb.aliases:
        assert goal_command.is_goal_control(f"{alias} x") is expected
    assert goal_command.is_goal_control(verb.name) is (verb.kind != "text")
    assert goal_command.is_goal_control("write the report") is False


def test_other_commands_with_sub_defs_keep_names_and_hints_in_sync():
    for cmd in COMMAND_REGISTRY:
        for sub in cmd.sub_defs:
            assert sub.name in cmd.subcommands
            assert sub.name in cmd.args_hint


def test_cli_completer_offers_every_goal_verb_after_the_command():
    from prompt_toolkit.document import Document
    from hermes_cli.commands_completion import SlashCommandCompleter

    got = {c.text for c in SlashCommandCompleter().get_completions(Document("/goal "), None)}
    assert got >= {v.name for v in GOAL_VERBS}
    stepish = {c.text for c in SlashCommandCompleter().get_completions(Document("/goal st"), None)}
    assert {"step", "style", "status"} <= stepish


def test_gateway_catalog_sends_subcommands_with_their_help():
    from tui_gateway.command_discovery import command_catalog

    subs = command_catalog(load_cfg=dict)["subs"]
    assert [s["name"] for s in subs["/goal"]] == [v.name for v in GOAL_VERBS]
    assert next(s["name"] for s in subs["/heartbeat"]) == "every"


def test_cli_completer_shows_the_verb_help():
    from prompt_toolkit.document import Document
    from hermes_cli.commands_completion import SlashCommandCompleter

    rows = {c.text: c.display_meta_text for c in SlashCommandCompleter().get_completions(Document("/goal "), None)}
    for v in GOAL_VERBS:
        assert rows[v.name] == v.help
