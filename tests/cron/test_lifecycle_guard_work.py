import random
from collections import Counter
from contextvars import copy_context
from weakref import ref

import pytest

from cron import lifecycle_guard as guard


def _count_lexes(monkeypatch):
    calls = Counter()
    shlex = guard.shlex.shlex

    def count(line, *args, **kwargs):
        calls[line, kwargs.get("punctuation_chars")] += 1
        return shlex(line, *args, **kwargs)

    monkeypatch.setattr(guard.shlex, "shlex", count)
    return calls


def _script(prefix, pad=42):
    return "\n".join(f"printf '%s' '{prefix}-{i:03d}-{'x' * pad}'" for i in range(200))


@pytest.mark.parametrize("pad", [28, 160])
def test_one_lex_per_line_across_lifecycle_checks(monkeypatch, pad):
    calls = _count_lexes(monkeypatch)
    script = _script(f"single-pass-{pad}", pad=pad)
    assert guard.scan_gateway_lifecycle(script, gateway_pid=8207) == (False, None)
    assert calls
    assert max(calls.values()) == 1


def test_repeated_heredoc_reuses_tokens_without_caching_verdict(monkeypatch, tmp_path):
    calls = _count_lexes(monkeypatch)
    script = (
        f"cat > note <<'BUILD_LOG'\n{_script('heredoc')}\nBUILD_LOG\nbash helper.sh"
    )
    helper = tmp_path / "helper.sh"
    helper.write_text("printf '%s' 'first-pass'\n")
    assert guard.scan_gateway_lifecycle(
        script, cwd=str(tmp_path), gateway_pid=8207
    ) == (False, None)
    assert calls
    calls.clear()
    assert guard.scan_gateway_lifecycle(
        script, cwd=str(tmp_path), gateway_pid=8207
    ) == (False, None)
    assert not calls
    helper.write_text("kill 8207\n")
    assert guard.scan_gateway_lifecycle(
        script, cwd=str(tmp_path), gateway_pid=8207
    ) == (True, None)
    assert guard.scan_gateway_lifecycle(
        script, cwd=str(tmp_path), gateway_pid=8208
    ) == (False, None)


def test_absent_guarded_words_do_not_enter_optional_lexer_passes(monkeypatch):
    calls = _count_lexes(monkeypatch)
    script = _script("plain-diagnostics")
    assert not guard.contains_gateway_lifecycle_command(script)
    assert not guard.contains_host_interpreter_kill(script)
    assert not guard.contains_launchctl_submit_command(script)
    assert guard.first_gateway_lifecycle_match(script) is None
    assert not calls


def test_lexing_scope_is_not_retained_by_copied_context(monkeypatch, tmp_path):
    inherited = []
    owners = []

    class ObservedLexing(guard._ShellLexing):
        def __init__(self):
            super().__init__()
            owners.append(ref(self))

    def read_remote(_path):
        inherited.append(copy_context())

    monkeypatch.setattr(guard, "_ShellLexing", ObservedLexing)
    assert guard.scan_gateway_lifecycle(
        "bash not-local.sh",
        cwd=str(tmp_path),
        read_remote_script=read_remote,
    ) == (False, None)
    assert len(inherited) == 1
    assert len(owners) == 1
    assert owners[0]() is None
    assert inherited[0].run(guard.scan_gateway_lifecycle, "echo inherited") == (
        False,
        None,
    )
    assert len(owners) == 2
    assert owners[1]() is None


@pytest.mark.parametrize(
    ("verb", "args", "lifecycle", "launchctl", "interpreter", "unsafe"),
    [
        ("launchctl", "submit -l fixture", False, True, False, True),
        ("systemctl", "stop hermes-gateway", True, False, False, True),
        ("hermes", "gateway restart", True, False, False, True),
        ("pkill", "python", True, False, True, True),
        ("kill", "8207", False, False, False, True),
        ("kill", "-0 8207", False, False, False, False),
        ("Stop-Process", "-Id 1, 8207", False, False, False, True),
        ("spps", "-Id 8207", False, False, False, True),
        ("taskkill", "/S fixture /PID:8207", False, False, False, False),
    ],
)
def test_randomized_spellings_keep_lifecycle_decisions(
    verb, args, lifecycle, launchctl, interpreter, unsafe
):
    rng = random.Random(295)
    spellings = [verb]
    for _ in range(20):
        position = rng.randrange(1, len(verb))
        escape = rng.choice(('""', "''", "\\"))
        spellings.append(verb[:position] + escape + verb[position:])
    for spelling in spellings:
        space = rng.choice((" ", "  ", "\t", " \\\n "))
        command = spelling + space + args
        assert guard.contains_gateway_lifecycle_command(command) is lifecycle, command
        assert guard.contains_launchctl_submit_command(command) is launchctl, command
        assert guard.contains_host_interpreter_kill(command) is interpreter, command
        assert guard.scan_gateway_lifecycle(command, gateway_pid=8207) == (
            unsafe,
            None,
        ), command


def test_lex_cache_is_independent_of_current_profile(monkeypatch):
    current = "same"
    monkeypatch.setattr(guard, "_current_profile_name", lambda: current)
    script = "hermes --profile same gateway stop"
    assert guard.scan_gateway_lifecycle(script) == (True, None)
    current = "other"
    assert guard.scan_gateway_lifecycle(script) == (False, None)
    current = "same"
    assert guard.scan_gateway_lifecycle(script) == (True, None)
