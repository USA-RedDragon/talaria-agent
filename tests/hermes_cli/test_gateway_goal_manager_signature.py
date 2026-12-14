"""The classic CLI on the shared gateway sets a goal through ``GatewayGoalManager``: it takes every keyword the
goal command passes to ``GoalManager.set`` (``start_after_turn`` from /goal set mid-run), so ``/goal <text>``
answers "Goal set" instead of failing with a TypeError the view never shows."""
import inspect

from hermes_cli.gateway_automation import GatewayGoalManager
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import GoalManager


def test_gateway_manager_set_takes_every_keyword_of_the_local_one():
    local = set(inspect.signature(GoalManager.set).parameters) - {"self"}
    remote = set(inspect.signature(GatewayGoalManager.set).parameters) - {"self"}
    assert local <= remote, local - remote


class _Connection:
    def __init__(self):
        self.calls = []

    def call(self, method, **params):
        self.calls.append((method, params))
        state = {"goal": params["args"][0] if params.get("args") else "", "status": "active", "max_turns": 0}
        import json
        return {"state": json.dumps(state), "value": json.dumps(state)}


def test_goal_set_through_the_gateway_manager_answers_goal_set():
    connection = _Connection()
    mgr = GatewayGoalManager("s1", connection, load=False)
    for mid_run in (False, True):
        result = dispatch_goal_command(mgr, "ship the cache", authorize_gate=lambda: None, mid_run=mid_run)
        assert "Goal set" in result.output, result.output
    sets = [p for m, p in connection.calls if p.get("call") == "set"]
    assert sets[0]["kwargs"] == {} and sets[1]["kwargs"] == {"start_after_turn": True}, sets
