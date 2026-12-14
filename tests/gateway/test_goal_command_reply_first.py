"""A slash command's reply never waits for the goal turn it starts: the command row is stored, the reply is
returned, and only then is the goal turn admitted (on the session's loop). An awaited admission held the
classic view's ``/goal`` reply behind a running turn, so "Goal set" never showed."""
import asyncio
from types import SimpleNamespace

from gateway import session_commands as sc


def test_the_reply_returns_before_the_goal_turn_is_admitted(monkeypatch):
    order = []
    release = asyncio.Event()

    async def execute(connection, ref, params, *, dispatch=False):
        return {"type": "exec", "output": "Goal set", "wake": "kick the goal"}

    async def record(connection, ref, params, dispatch, result):
        order.append("row")
        return result

    async def admit(connection, ref, text):
        order.append("admit-start")
        await release.wait()
        order.append(("admitted", text))

    monkeypatch.setattr(sc, "_execute_command", execute)
    monkeypatch.setattr(sc, "_record_command_result", record)
    monkeypatch.setattr(sc, "_admit_goal_turn", admit)

    async def main():
        ref = SimpleNamespace(session_id="s1")
        reply = await asyncio.wait_for(sc.execute_command(object(), ref, {}), 2)
        order.append("reply")
        assert reply == {"type": "exec", "output": "Goal set"}
        await asyncio.sleep(0)  # the scheduled admission starts on the loop after the reply
        release.set()
        for _ in range(20):
            if ("admitted", "kick the goal") in order:
                break
            await asyncio.sleep(0.01)

    asyncio.run(main())
    assert order[:2] == ["row", "reply"], order
    assert ("admitted", "kick the goal") in order and order.count("admit-start") == 1, order


def test_a_command_without_a_wake_admits_nothing(monkeypatch):
    calls = []

    async def execute(connection, ref, params, *, dispatch=False):
        return {"type": "exec", "output": "Goal paused"}

    async def record(connection, ref, params, dispatch, result):
        return result

    async def admit(connection, ref, text):
        calls.append(text)

    monkeypatch.setattr(sc, "_execute_command", execute)
    monkeypatch.setattr(sc, "_record_command_result", record)
    monkeypatch.setattr(sc, "_admit_goal_turn", admit)

    async def main():
        await sc.execute_command(object(), SimpleNamespace(session_id="s1"), {})
        await asyncio.sleep(0.05)

    asyncio.run(main())
    assert calls == []
