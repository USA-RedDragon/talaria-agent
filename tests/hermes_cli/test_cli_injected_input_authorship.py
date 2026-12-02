"""Text the CLI queues for itself (a goal continuation, a /loop tick, a heartbeat, a note about the browser) is
stored as Hermes' own row, not as the user's message."""

from __future__ import annotations

import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.authorship import GOAL, NOTE, authorship_of
from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin
from hermes_cli.cli_injected_input import InjectedInput

GOAL_TEXT = "[Continuing toward your standing goal]\nGoal: make the loader faster\nContinue working toward this goal."


def _stage(message):
    cli = SimpleNamespace(conversation_history=[])
    agent = SimpleNamespace(_session_persist_lock=None, _session_messages=None)
    CLIChatTurnMixin._chat_stage_user_message(cli, agent, message)
    return agent._pending_cli_user_message


def test_a_typed_line_is_staged_as_the_users_and_injected_input_as_hermes():
    assert authorship_of(_stage("make it faster")) == {"by": "user"}
    row = _stage(InjectedInput(GOAL_TEXT, GOAL))
    assert authorship_of(row) == {"by": "hermes", "kind": "goal"}
    assert row["content"] == GOAL_TEXT


def test_the_goal_command_queues_its_continuation_as_hermes_goal():
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    cli = SimpleNamespace(_pending_input=queue.Queue())
    assert CLICommandsMixin._kick_goal(cli, GOAL_TEXT) is True
    queued = cli._pending_input.get_nowait()
    assert isinstance(queued, InjectedInput) and queued == GOAL_TEXT and queued.kind == GOAL


def test_the_browser_note_is_hermes_note():
    from hermes_cli.cli_commands_mixin import _note_input

    note = _note_input("[System note: the browser tools were disconnected]")
    assert isinstance(note, InjectedInput) and note.kind == NOTE


def test_the_process_loop_keeps_the_author_through_its_input_cleanups():
    from hermes_cli.cli_tui_runtime_mixin import CLITuiRuntimeMixin

    queued = InjectedInput(GOAL_TEXT, GOAL)
    cli = MagicMock()
    cli._tui_unwrap_input.return_value = (queued, False, False)
    cli._pending_resume_sessions = []
    cli._typed_voice_stop.return_value = False
    cli.handle_bang_shell.return_value = False
    CLITuiRuntimeMixin._tui_process_one_input(cli, queued)
    message = cli.chat.call_args.args[0]
    assert isinstance(message, InjectedInput) and message.kind == GOAL
