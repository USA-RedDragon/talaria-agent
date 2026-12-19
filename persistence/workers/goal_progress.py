"""Wire projection of the assigned session's goal for the in-turn progress guard."""

import json


def active_goal_progress_plan(raw: str | None) -> list[dict]:
    """Expose only the fields needed to count completed steps or verify their artifacts."""
    if not raw:
        return []
    try:
        # Goal timestamps historically accept non-finite values; carry those as strings so
        # the strict receipt encoder can store them and GoalStep's float conversion stays the same.
        goal = json.loads(raw, parse_constant=str)
    except ValueError:
        return []
    if not isinstance(goal, dict) or goal.get('status', 'active') != 'active':
        return []
    plan = goal.get('plan')
    if not isinstance(plan, list):
        return []
    fields = ('id', 'status', 'done_when', 'created_at', 'newer_than')
    return [{key: step[key] for key in fields if key in step}
            for step in plan if isinstance(step, dict) and step.get('id')]