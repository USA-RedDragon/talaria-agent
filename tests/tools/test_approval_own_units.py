"""Smart approval: stopping a systemd user unit is the chat's own when the device proves its processes are.

Invariants:
  1. ``systemctl --user stop|kill|restart|try-restart|reset-failed <unit>`` lists the unit's processes on the device
     (its cgroup) and proves each from the device's records (``process_owners``): own only when the unit has at
     least one process and every process runs in a command, or an adopted ``systemd-run`` unit, of this chat.
  2. A unit another chat started is refused "started by another chat"; a unit no talaria command started "runs
     in no talaria command"; a unit with no process (inactive, gone) has nothing that proves who started it.
  3. A system-scope ``systemctl`` (no ``--user``) is not the chat's to prove: the judge decides.
  4. A command made of read-only steps, own unit stops, own ``rm -r`` and own kills, split on ``; && ||``, is own;
     one unproven step makes it not own, and the fact names every unproven target with its reason.
"""

from __future__ import annotations

import re
import types

import pytest

from tools import approval_automode as A
from tools import approval_own_jobs as J
from tools import approval_own_lineage as L
from tools import created_paths as cp

CHAT = "20261213_weather"
UNIT = "sdk-osxcross.service"


@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append({"stage": stage, "user": user})
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Interfere With Workloads</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    (h / "spare" / "apple-sdk" / "osxcross-out").mkdir(parents=True)
    (h / "spare" / "other").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    yield h


class Device:
    """A device: answers the unit's cgroup probe and the records of who started each process."""

    def __init__(self, units=None, rows=None, fail=False):
        self.units, self.rows, self.fail, self.asked = units or {}, rows or {}, fail, []

    def process_owners(self, pids):
        if self.fail:
            raise TimeoutError("device did not answer")
        return {p: self.rows.get(p, ("", "", "", "")) for p in pids}

    def execute(self, command, cwd="", *, timeout=None, **_k):
        self.asked.append(command)
        m = re.search(r"--value -- '([^']+)'", command)
        if m and m.group(1) in self.units:
            return {"output": "".join(f"{p}\n" for p in self.units[m.group(1)]), "returncode": 0}
        return {"output": "", "returncode": 0}  # the probe exits 0 with no PID for a unit that is gone


def _agent(chat=CHAT, by=None, sid="sess-weather"):
    return types.SimpleNamespace(session_id=sid, _current_task_id="turn-1", _process_owner_task_ids={"turn-1"},
                                 _inherited_conversation_id=chat, _subagent_id=by, _parent_subagent_id=None,
                                 _approval_review_messages=[], _session_db=None)


def _review(monkeypatch, device, command, agent=None):
    monkeypatch.setattr(L, "_task_env", lambda a: device)
    return A.review("terminal", {"command": command}, agent=agent or _agent(), messages=[], cwd=None)


def _check(monkeypatch, device, command, agent=None):
    monkeypatch.setattr(L, "_task_env", lambda a: device)
    return J.check("terminal", {"command": command}, agent or _agent(), [])


def _traced(home, agent=None):
    """The build's systemd-run wrote ~/spare/apple-sdk, traced by the device."""
    cp.record(agent or _agent(), [{"path": str(home / "spare" / "apple-sdk"), "dir": True, "uid": 1000}],
              "terminal", "systemd-run --user --unit sdk-osxcross docker buildx build", source="trace")


OWN = {UNIT: [4100, 4101]}
OWN_ROWS = {4100: (UNIT, CHAT, CHAT, "sess-weather"), 4101: (UNIT, CHAT, CHAT, "sess-weather")}


def test_an_own_systemd_run_unit_can_be_stopped(judge, monkeypatch, home):
    v = _review(monkeypatch, Device(OWN, OWN_ROWS), "systemctl --user stop sdk-osxcross")
    assert v.decision == "allow" and judge == []


def test_stop_then_is_active_then_rm_of_its_traced_output_in_one_command(judge, monkeypatch, home):
    _traced(home)
    cmd = ("systemctl --user stop sdk-osxcross; systemctl --user is-active sdk-osxcross; "
           "rm -rf ~/spare/apple-sdk/osxcross-out")
    assert _review(monkeypatch, Device(OWN, OWN_ROWS), cmd).decision == "allow" and judge == []


def test_rm_inside_a_traced_own_dir_alone_is_own(judge, monkeypatch, home):
    _traced(home)
    assert _review(monkeypatch, Device(), "rm -rf ~/spare/apple-sdk/osxcross-out").decision == "allow"
    assert judge == []


def test_a_subagent_unit_counts_for_the_chat_and_options_are_fine(judge, monkeypatch, home):
    rows = {4100: (UNIT, CHAT, "sa-0-x", "s"), 4101: (UNIT, CHAT, "sa-0-x", "s")}
    for cmd in ("systemctl --user --no-block stop sdk-osxcross.service",
                "systemctl --user kill -s KILL sdk-osxcross", "systemctl --user kill --signal=TERM sdk-osxcross",
                "systemctl -q --user restart sdk-osxcross", "systemctl --user reset-failed sdk-osxcross"):
        assert _check(monkeypatch, Device(OWN, rows), cmd).own, cmd


def test_another_chats_unit_is_refused_as_started_by_another_chat(judge, monkeypatch, home):
    rows = {4100: (UNIT, "20261213_other", "20261213_other", "s"), 4101: OWN_ROWS[4101]}
    job = _check(monkeypatch, Device(OWN, rows), "systemctl --user stop sdk-osxcross")
    assert job is not None and not job.own
    assert "started by another chat" in job.fact and UNIT in job.fact
    v = _review(monkeypatch, Device(OWN, rows), "systemctl --user stop sdk-osxcross")
    assert v.decision == "block" and "started by another chat" in judge[0]["user"]


def test_a_unit_no_talaria_command_started_is_refused(judge, monkeypatch, home):
    job = _check(monkeypatch, Device(OWN, {}), "systemctl --user stop sdk-osxcross")
    assert job is not None and not job.own and "runs in no talaria command" in job.fact


def test_an_inactive_unit_proves_nothing(judge, monkeypatch, home):
    job = _check(monkeypatch, Device({}, {}), "systemctl --user stop sdk-osxcross")
    assert job is not None and not job.own
    assert "sdk-osxcross.service has no running process, so nothing proves who started it" in job.fact


def test_a_device_that_cannot_answer_proves_nothing(judge, monkeypatch, home):
    job = _check(monkeypatch, Device(OWN, fail=True), "systemctl --user stop sdk-osxcross")
    assert job is not None and not job.own and "could not report" in job.fact


def test_system_scope_systemctl_is_left_to_the_judge(judge, monkeypatch, home):
    for cmd in ("systemctl stop sdk-osxcross", "sudo systemctl stop nginx", "sudo -n systemctl --user stop x",
                "systemctl --system stop sdk-osxcross"):
        assert _check(monkeypatch, Device(OWN, OWN_ROWS), cmd) is None, cmd


def test_unit_names_are_strict(judge, monkeypatch, home):
    for cmd in ("systemctl --user stop 'sdk-*'", "systemctl --user stop 'a b'", "systemctl --user stop",
                "systemctl --user stop -- --foo", "systemctl --user stop sdk-osxcross --now-or-never",
                "systemctl --user stop sdk-osxcross | sh"):
        job = _check(monkeypatch, Device(OWN, OWN_ROWS), cmd)
        assert job is None or not job.own, cmd


def test_the_probe_quotes_the_unit_name(judge, monkeypatch, home):
    dev = Device(OWN, OWN_ROWS)
    _check(monkeypatch, dev, "systemctl --user stop sdk-osxcross")
    assert any("--value -- 'sdk-osxcross.service'" in c for c in dev.asked)


def test_combined_stop_and_rm_with_one_unproven_part_names_each(judge, monkeypatch, home):
    _traced(home)
    other = home / "spare" / "other"
    cmd = f"systemctl --user stop sdk-osxcross && rm -rf {other}"
    job = _check(monkeypatch, Device({}, {}), cmd)
    assert job is not None and not job.own
    assert "sdk-osxcross.service has no running process" in job.fact and str(other) in job.fact
    assert set(job.unproven) == {UNIT, str(other)}
    v = _review(monkeypatch, Device({}, {}), cmd)
    assert v.decision == "block" and v.detail.get("job_fact") == job.fact


def test_combined_own_stop_and_own_kill(judge, monkeypatch, home):
    rows = {**OWN_ROWS, 5000: ("talaria-cmd-0123456789abcdef.scope", CHAT, CHAT, "s")}
    job = _check(monkeypatch, Device(OWN, rows), "systemctl --user stop sdk-osxcross; kill 5000")
    assert job is not None and job.own


def test_a_systemd_unit_fact_does_not_call_it_a_talaria_command(judge, monkeypatch, home):
    from tools import approval_own_scopes as S
    rows = {4100: (UNIT, "other", "other", "s")}
    machine = types.SimpleNamespace(local=False, env=Device(rows=rows))
    _own, why = S.prove(_agent(), machine, [4100])
    assert why[4100] == f"its unit ({UNIT}) was started by another chat"
