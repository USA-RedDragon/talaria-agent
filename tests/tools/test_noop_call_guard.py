"""A call that only prints a constant is a stub: it is refused, not run."""

import json

import pytest

from tools.noop_call_guard import noop_call_error


@pytest.mark.parametrize("code", [
    'print("stopping")',
    "print('done')\n",
    'print("a", "b")',
    "print()",
    'print("x")\nprint("y")',
    "pass",
])
def test_python_that_only_prints_a_constant_is_a_noop(code):
    err = noop_call_error("execute_code", {"code": code})
    assert err and "no-op" in err and "do not repeat" in err.lower()


@pytest.mark.parametrize("code", [
    'print(open("f").read())',
    'x = 1\nprint(x)',
    'print(f"{1+1}")',
    'import os\nprint(os.getcwd())',
    'from hermes_tools import missing\nprint("unreachable")',
    'print("a" + str(len("b")))',
    "def f(:",
    "",
])
def test_python_that_computes_or_reads_is_not_a_noop(code):
    assert noop_call_error("execute_code", {"code": code}) is None


def test_other_tools_are_untouched():
    assert noop_call_error("read_file", {"path": "x"}) is None
    assert noop_call_error("terminal", {"command": "echo stopping"}) is None


def test_execute_code_returns_the_error_and_does_not_run():
    from tools.code_execution_tool import execute_code

    out = json.loads(execute_code('print("stopping")'))
    assert "no-op" in out["error"]
    assert "output" not in out or not out.get("output")
