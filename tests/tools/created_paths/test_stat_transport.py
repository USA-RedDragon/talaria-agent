import json
import shlex
from types import SimpleNamespace

from tools import created_paths as cp, file_tools, terminal_tool_sudo as sudo
from tools.environments.local import LocalEnvironment
from tools.file_operations import ShellFileOperations


def test_only_generated_settlement_probes_avoid_background_scans(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    agent = SimpleNamespace(session_id="stat-transport", _current_task_id="probe")
    paths = [tmp_path / f"it's {i} && $(touch unexpected) &" for i in range(12)]
    for path in paths:
        path.write_text("abc", encoding="utf-8")
    ledger = cp._file(agent.session_id)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    entries = [{"path": str(p), "by": agent.session_id, "source": "file_tool"} for p in paths]
    ledger.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    env = LocalEnvironment(cwd=str(tmp_path), persistent=False)
    ops = ShellFileOperations(env)
    monkeypatch.setattr(file_tools, "_get_file_ops", {"probe": ops}.__getitem__)
    probes, scans = [], []
    prepare = env._prepare_command
    scan = sudo._scan_shell

    def prepared(command):
        probes.append(command)
        return prepare(command)

    def scanned(command, background=False):
        if background:
            scans.append(command)
        return scan(command, background=background)

    monkeypatch.setattr(env, "_prepare_command", prepared)
    monkeypatch.setattr(sudo, "_scan_shell", scanned)
    expected = "for p in " + shlex.join(list(map(str, paths))) + "; do " + cp._STAT_ONE + "done; echo DONE"
    try:
        assert cp.settle_gone(agent) == []
        paths[-1].unlink()
        assert cp.settle_gone(agent) == [str(paths[-1])]
        assert probes == [expected, expected]
        assert not (tmp_path / "unexpected").exists()
        assert scans == []
        assert cp.agent_run(agent)(expected)[0] == 0
        arbitrary = expected + "; true && true & wait"
        assert cp.agent_run(agent)(arbitrary)[0] == 0
        assert scans == [expected, arbitrary]
        monkeypatch.setattr(env, "_prepare_command", lambda command: prepare(command + "; true && true & wait"))
        found = cp.stat_paths(cp.agent_run(agent), map(str, paths))
        assert found == {str(p): {"dir": False, "size": 3} for p in paths[:-1]}
        assert scans == [expected, arbitrary, arbitrary]
    finally:
        env.cleanup()
