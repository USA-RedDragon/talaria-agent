"""Refuse stub tool calls: Python that only prints a constant.

A model that has nothing to run sometimes emits ``print("stopping")`` to fill
a step. It does no work, shows a 'Done' card and costs a round trip, so the
call is answered with an error and never runs.
"""

import ast
from typing import Any, Optional

_MESSAGE = (
    "This call was a no-op: it only prints a constant string, so nothing was run. "
    "Do not repeat it. If you are finished, end your turn with a text reply; "
    "if you are waiting for something, say so in text or use a real wait "
    "(process_manage wait, or end the turn for a background result)."
)


def _constant_print(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Pass,)):
        return True
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    call = node.value
    return (
        isinstance(call.func, ast.Name) and call.func.id == "print"
        and all(isinstance(a, ast.Constant) for a in call.args)
        and all(isinstance(k.value, ast.Constant) for k in call.keywords)
    )


def _python_is_noop(code: str) -> bool:
    try:
        body = ast.parse(code).body
    except SyntaxError:
        return False
    return bool(body) and all(_constant_print(n) for n in body)


def noop_call_error(tool: str, args: dict[str, Any]) -> Optional[str]:
    """The error to return for a stub call of ``tool``, or None when it does work."""
    if tool == "execute_code":
        code = args.get("code")
        if isinstance(code, str) and _python_is_noop(code):
            return _MESSAGE
    return None
