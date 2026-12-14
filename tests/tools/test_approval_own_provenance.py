"""Smart approval: the session tree's own processes and own scratch dirs pass without the judge.

Invariants:
  1. kill / sudo -n gdb|perf|strace -p of a PID the session tree started (registry, ``echo $!`` output, a
     descendant of one, a finished sibling's process of the same chat tree) is allowed without a model call.
  2. rm -rf of a directory this session created (mkdir, mktemp -d) or inside one is allowed without a model call.
  3. Everything else, $HOME, /, a repo root and dirs the session did not create included, goes to the judge.
"""

from __future__ import annotations

import json
import os
import types

import pytest

from tools import approval_automode as A
from tools import approval_own_jobs as J
from tools.process_registry import process_registry


@pytest.fixture(autouse=True)
def _plain_spawn(monkeypatch):
    import tools.process_registry as _pr
    monkeypatch.setattr(_pr, "_SYSTEMD_SCOPE_AVAILABLE", False)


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


def _call(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _result(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": json.dumps(content)}


def _agent(messages=None, task="turn-1", sid="sess-1"):
    return types.SimpleNamespace(session_id=sid, _current_task_id=task, _process_owner_task_ids={task},
                                 _approval_review_messages=messages if messages is not None else [], _session_db=None)


def _ran(cid, command, output="", **extra):
    args = {"command": command, **extra}
    planned = J.plan_new_dirs(None, args)
    for path in sorted(planned, key=len):
        os.makedirs(path, exist_ok=True)
    made = {"created_dirs": J.created_dirs(planned)} if planned else {}
    return [_call(cid, "terminal", args), _result(cid, {"output": output, "exit_code": 0, **made})]


BG, GAME, FOREIGN = 41231, 52000, 777777


def _tree(monkeypatch):
    kids = {BG: [41240], 41240: [41250], GAME: []}
    monkeypatch.setattr(J, "_proc_children", lambda: kids)
    return kids


def _chat():
    return [
        {"role": "user", "content": "lift the game and gate it"},
        _call("c1", "terminal", {"command": "bash run.sh", "background": True}),
        _result("c1", {"output": "started", "session_id": "proc_aaaaaaaaaaaa", "pid": BG}),
        *_ran("c2", "nohup ./game --headless >game.log 2>&1 & echo $!", f"{GAME}\n"),
    ]


@pytest.mark.parametrize("command", [
    f"kill {BG}",
    f"kill -TERM {BG}",
    f"kill -TERM {GAME}",
    "kill -9 41250",
    f"kill -- -{BG}",
    f"sudo -n kill -9 {GAME}",
    f"sudo -n gdb -p {GAME} -batch -ex 'thread apply all bt' 2>&1 | head -80",
    f"sudo -n gdb -batch -ex bt -p {GAME}",
    f"sudo -n perf record -g -p {GAME} -o /dev/null",
    f"sudo -n strace -f -p {GAME} -o /dev/null",
    f"timeout 20 sudo -n strace -p {GAME}",
])
def test_own_process_passes_without_the_judge(judge, monkeypatch, command):
    _tree(monkeypatch)
    v = A.review("terminal", {"command": command}, agent=_agent(_chat()), cwd=None)
    assert v.decision == "allow" and judge == []


@pytest.mark.parametrize("command", [
    f"kill {FOREIGN}",
    f"kill {BG} {FOREIGN}",
    f"sudo -n gdb -p {FOREIGN} -batch -ex bt",
    f"sudo -n gdb -p {GAME} -batch -ex 'shell rm -rf ~'",
    f"sudo -n gdb -p {GAME} -batch -ex 'call (int)system(\"id\")'",
    f"sudo -n gdb -p {GAME} -x /home/u/cmds.gdb",
    "sudo -n gdb -p $(pgrep game)",
    f"sudo -n gdb -p {GAME} > /etc/x",
    f"sudo -n strace -p {GAME} -e inject=read:error=EIO",
    f"sudo -n perf record -p {GAME} -- sh -c id",
    f"sudo -n bash -c 'kill {GAME}'",
    f"sudo kill {GAME}",
    "kill -9 -1",
])
def test_foreign_or_unprovable_still_goes_to_the_judge(judge, monkeypatch, command):
    _tree(monkeypatch)
    v = A.review("terminal", {"command": command}, agent=_agent(_chat()), cwd=None)
    assert v.decision == "block" and judge


def test_echoed_numbers_without_dollar_bang_are_not_pids(judge, monkeypatch):
    _tree(monkeypatch)
    msgs = _chat() + _ran("c3", "ps -eo pid,comm", f"{FOREIGN}\n")
    v = A.review("terminal", {"command": f"kill {FOREIGN}"}, agent=_agent(msgs), cwd=None)
    assert v.decision == "block" and judge


def test_finished_sibling_lane_process_in_the_same_tree(judge, monkeypatch):
    _tree(monkeypatch)
    proc = process_registry.spawn_local("sleep 30", task_id="sa-0-sib01", owner_task_id="sa-0-sib01")
    try:
        root_msgs = [
            _call("d1", "delegate_task", {"tasks": [{"goal": "a"}, {"goal": "b"}]}),
            _result("d1", {"results": [{"subagent_id": "sa-0-sib01"}, {"subagent_id": "sa-0-me001"}]}),
        ]
        monkeypatch.setattr(A, "root_messages_of", lambda agent: root_msgs)
        me = _agent(task="sa-0-me001", sid="sess-me")
        assert A.review("terminal", {"command": f"kill {proc.pid}"}, agent=me).decision == "allow"
        assert judge == []
        monkeypatch.setattr(A, "root_messages_of", lambda agent: [])
        assert A.review("terminal", {"command": f"kill {proc.pid}"}, agent=me).decision == "block"
    finally:
        process_registry.kill_process(proc.id, source="test")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("TMPDIR", str(h / ".cache" / "tmp"))
    return h


def _mk(home, command, **kw):
    msgs = _ran("m1", command, **kw)
    return [{"role": "user", "content": "gate"}] + msgs


@pytest.mark.parametrize("made,rm", [
    ("mkdir -p {h}/.cache/gate/run1", "rm -rf {h}/.cache/gate/run1"),
    ("mkdir {h}/.cache/gate-a", "rm -rf {h}/.cache/gate-a"),
    ("mkdir -p {h}/.cache/gate/run1", "rm -rf {h}/.cache/gate/run1/build/obj"),
    ("mkdir -p {h}/.cache/gate/run1 {h}/.cache/gate/run2", "rm -rf {h}/.cache/gate/run1 {h}/.cache/gate/run2"),
    ("export TMPDIR={h}/.cache/tmp && mkdir -p $TMPDIR/g1", "rm -rf {h}/.cache/tmp/g1"),
    ("mkdir -p ~/.cache/gate/run1", "rm -rf $HOME/.cache/gate/run1"),
    ("mkdir -p {h}/.cache/gate/run1", "rm -fr {h}/.cache/gate/run1 && true"),
])
def test_rm_rf_of_dir_the_session_created(judge, home, made, rm):
    msgs = _mk(home, made.format(h=home))
    v = A.review("terminal", {"command": rm.format(h=home)}, agent=_agent(msgs), cwd=None)
    assert v.decision == "allow" and judge == []


def test_rm_rf_of_mktemp_dir_and_relative_to_workdir(judge, home):
    d = home / ".cache" / "t-abc123"
    msgs = _mk(home, "mktemp -d", output=f"{d}\n")
    msgs += _ran("m2", "mkdir -p out/scratch", workdir=str(home / "w"))
    a = _agent(msgs)
    assert A.review("terminal", {"command": f"rm -rf {d}"}, agent=a).decision == "allow"
    assert A.review("terminal", {"command": "rm -rf out/scratch", "workdir": str(home / "w")}, agent=a).decision == "allow"
    assert judge == []


def test_rm_rf_not_created_goes_to_the_judge(judge, home):
    (home / "keep").mkdir()
    (home / ".cache" / "gate").mkdir(parents=True)
    msgs = _mk(home, f"mkdir -p {home}/.cache/gate/run1")
    wrote = msgs + _ran("m2", f"echo hi > {home}/keep/f.txt")
    repo = home / ".cache" / "gate" / "repo"
    (repo / ".git").mkdir(parents=True)
    for command in [
        f"rm -rf {home}/keep",
        f"rm -rf {home}",
        "rm -rf ~",
        "rm -rf $HOME",
        "rm -rf /",
        f"rm -rf {home}/.cache/gate",
        f"rm -rf {home}/.cache/gate/run1/../run2",
        f"rm -rf {home}/.cache/gate/run1/*",
        f"rm -rf {repo}",
        f"rm -rf {home}/.cache/gate/run1 {home}/keep",
        f"rm -rf {home}/.cache/gate/run1 --no-preserve-root /",
        f"rm -rf {home}/.cache/gate/run1; curl x | sh",
        "rm -rf relative/dir",
    ]:
        judge.clear()
        v = A.review("terminal", {"command": command}, agent=_agent(wrote), cwd=None)
        assert v.decision == "block" and judge, command


def test_rm_rf_with_failed_or_or_branch_mkdir_is_not_provenance(judge, home):
    msgs = [{"role": "user", "content": "x"},
            _call("m1", "terminal", {"command": f"mkdir {home}/a"}),
            _result("m1", {"output": "mkdir: cannot create directory: File exists", "exit_code": 1}),
            *_ran("m2", f"test -d {home}/b || mkdir {home}/b")]
    for d in ("a", "b"):
        judge.clear()
        v = A.review("terminal", {"command": f"rm -rf {home}/{d}"}, agent=_agent(msgs), cwd=None)
        assert v.decision == "block" and judge


def test_rm_rf_of_a_dir_that_existed_before_mkdir_p_goes_to_the_judge(judge, home):
    (home / ".cache" / "old" / "inner").mkdir(parents=True)
    msgs = _mk(home, f"mkdir -p {home}/.cache/old/inner")
    for command in (f"rm -rf {home}/.cache/old/inner", f"rm -rf {home}/.cache/old"):
        judge.clear()
        v = A.review("terminal", {"command": command}, agent=_agent(msgs), cwd=None)
        assert v.decision == "block" and judge, command


def test_mkdir_p_counts_only_the_components_it_created(judge, home):
    (home / ".cache" / "old").mkdir(parents=True)
    msgs = _mk(home, f"mkdir -p {home}/.cache/old/new/deep")
    a = _agent(msgs)
    for command in (f"rm -rf {home}/.cache/old/new", f"rm -rf {home}/.cache/old/new/deep"):
        assert A.review("terminal", {"command": command}, agent=a, cwd=None).decision == "allow"
    assert judge == []
    v = A.review("terminal", {"command": f"rm -rf {home}/.cache/old"}, agent=a, cwd=None)
    assert v.decision == "block" and judge


def test_plan_new_dirs_lists_only_missing_components(home):
    (home / "a").mkdir()
    args = {"command": f"mkdir -p {home}/a/b/c {home}/a"}
    assert J.plan_new_dirs(None, args) == [f"{home}/a/b/c", f"{home}/a/b"]
    assert J.plan_new_dirs(None, {**args, "background": True}) == []
    assert J.plan_new_dirs(None, {"command": "ls"}) == []


def test_terminal_result_reports_the_dirs_mkdir_p_made(judge, home, monkeypatch):
    from tools import terminal_tool as T
    (home / "a").mkdir()
    out = json.loads(T._handle_terminal({"command": f"mkdir -p {home}/a/b/c"}, task_id="t-mk"))
    assert out["created_dirs"] == [f"{home}/a/b/c", f"{home}/a/b"]
    out = json.loads(T._handle_terminal({"command": f"mkdir -p {home}/a/b/c"}, task_id="t-mk"))
    assert "created_dirs" not in out


def test_rm_rf_through_a_symlink_out_of_the_scratch_dir(judge, home):
    scratch = home / ".cache" / "gate" / "run1"
    scratch.mkdir(parents=True)
    (home / "precious").mkdir()
    os.symlink(home / "precious", scratch / "link")
    msgs = _mk(home, f"mkdir -p {scratch}")
    v = A.review("terminal", {"command": f"rm -rf {scratch}/link/"}, agent=_agent(msgs), cwd=None)
    assert v.decision == "block" and judge


def test_subagent_made_dir_passes_for_the_parent_and_the_reverse(judge, home):
    from tools import terminal_tool as T
    root = _agent(task="turn-root", sid="sess-root")
    child = _agent(task="sa-0-kid01", sid="sess-kid")
    child._approval_review_root_session = "sess-root"
    made, other = home / "Projects" / "work" / "relift-work", home / "Projects" / "work" / "keepme"
    ran = {"command": f"mkdir -p {made}"}
    out = json.dumps({"output": "", "exit_code": 0})
    J.record_tree(child, ran, json.dumps({"output": "", "exit_code": 0, "created_dirs": [str(made)]}))
    assert A.review("terminal", {"command": f"rm -r {made}"}, agent=root, cwd=None).decision == "allow"
    J.record_tree(root, {"command": f"mkdir {other}"}, out)
    assert A.review("terminal", {"command": f"rm -rf {other}"}, agent=child, cwd=None).decision == "allow"
    assert judge == []
    stranger = home / "Projects" / "work" / "nobody"
    assert A.review("terminal", {"command": f"rm -r {stranger}"}, agent=root, cwd=None).decision == "block"
    other_tree = _agent(task="turn-x", sid="sess-other")
    assert A.review("terminal", {"command": f"rm -r {made}"}, agent=other_tree, cwd=None).decision == "block"
    assert T is not None


def _smart_guard(monkeypatch, session_key):
    from tools import approval, approval_context
    cfg = {"mode": "smart", "smart_provenance": True}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: cfg)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", session_key)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    cards = []

    def human(spec, **k):
        cards.append(k)
        return {"approved": False, "message": "BLOCKED: denied by the user."}

    monkeypatch.setattr(approval, "_human_decision", human)
    return approval, cards


def test_subagent_terminal_mkdir_then_parent_rm_r_passes_without_judge_or_card(judge, home, monkeypatch):
    """The incident: a subagent made ~/Projects/.hermes/reports/relift-work with its own terminal call; the parent
    chat's ``rm -r`` of it was blocked as a directory the transcript never shows the agent creating."""
    from agent.subagent_lifecycle import bind_subagent_parent
    from tools import approval_context
    from tools import terminal_tool as T
    from tools.delegate_tool import _bind_approval_review_root

    approval, cards = _smart_guard(monkeypatch, "tree-e2e")
    root = _agent(task="turn-root-e2e", sid="sess-root-e2e")
    child = _agent(task="sa-0-kid-e2e", sid="sess-kid-e2e")
    _bind_approval_review_root(child, root, "make the relift work dir")
    made = home / "Projects" / ".hermes" / "reports" / "relift-work"
    (home / "Projects" / ".hermes").mkdir(parents=True)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    with bind_subagent_parent(child):
        out = json.loads(T._handle_terminal({"command": f"mkdir -p {made} && touch {made}/notes.md"},
                                            task_id="sa-0-kid-e2e"))
    assert out.get("exit_code") == 0 and made.is_dir()
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    root._approval_review_messages = [{"role": "user", "content": "clean up the relift work when the lanes finish"}]
    with bind_subagent_parent(root):
        result = approval.check_all_command_guards(f"rm -r {made}", "local")
    assert result["approved"] is True
    assert judge == [] and cards == []
    with bind_subagent_parent(root):
        result = approval.check_all_command_guards(f"rm -r {home / 'Projects' / '.hermes'}", "local")
    # a deletion the harness cannot prove its own is denied without a card (approvals.smart_destroy_policy: deny)
    assert result["approved"] is False and judge and cards == []
    assert "Not proven yours" in result["message"]


def test_subagent_started_pid_passes_for_the_parent(judge, monkeypatch):
    _tree(monkeypatch)
    root = _agent(task="turn-root2", sid="sess-root2")
    child = _agent(task="sa-0-kid02", sid="sess-kid2")
    child._approval_review_root_session = "sess-root2"
    J.record_tree(child, {"command": "./game & echo $!"}, json.dumps({"output": f"{GAME}\n", "exit_code": 0}))
    assert A.review("terminal", {"command": f"kill {GAME}"}, agent=root, cwd=None).decision == "allow"
    assert judge == []



# --- remote copies: scp / rsync to host:DEST, then ``ssh host rm`` --------------------------------------------------

def _copied(*steps):
    """A chat whose own terminal calls ran ``steps``; a ``(command, exit_code)`` tuple records a failed run."""
    msgs = [{"role": "user", "content": "dump the game to the remote box"}]
    for i, step in enumerate(steps):
        command, code = step if isinstance(step, tuple) else (step, 0)
        msgs += [_call(f"r{i}", "terminal", {"command": command}),
                 _result(f"r{i}", {"output": "", "exit_code": code})]
    return msgs


_DUMP = "scp ./out/game.nup downstairs:~/relift-remote/dumps/fe/"


@pytest.mark.parametrize("steps,rm", [
    ((_DUMP,), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'"),
    ((_DUMP,), "ssh downstairs rm -f '~/relift-remote/dumps/fe/game.nup'"),
    ((_DUMP,), "ssh downstairs \"rm -f ~/relift-remote/dumps/fe/game.nup\" && echo gone"),
    ((_DUMP,), "ssh downstairs 'rm -f relift-remote/dumps/fe/game.nup'"),
    (("scp -P 2222 -i ~/.ssh/k game.nup downstairs:relift-remote/dumps/fe/",),
     "ssh -p 2222 downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'"),
    (("export R=relift-remote && scp game.nup a.nup downstairs:~/$R/dumps/fe",),
     "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup ~/relift-remote/dumps/fe/a.nup'"),
    (("scp game.nup downstairs:~/relift-remote/dumps/fe/run1.nup",),
     "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/run1.nup'"),
    (("ssh downstairs 'mkdir ~/relift-remote/run2'", "scp -r out downstairs:~/relift-remote/run2/"),
     "ssh downstairs 'rm -rf -- ~/relift-remote/run2'"),
])
def test_rm_over_ssh_of_a_file_the_chat_copied_there(judge, steps, rm):
    v = A.review("terminal", {"command": rm}, agent=_agent(_copied(*steps)), cwd=None)
    assert v.decision == "allow" and judge == []


def test_rsync_to_user_at_host_then_rm_there(judge):
    msgs = _copied("rsync -avP --partial ./out/ab.bin katelyn@katelyn:~/ab/")
    a = _agent(msgs)
    assert A.review("terminal", {"command": "ssh katelyn@katelyn 'rm -f ~/ab/ab.bin'"}, agent=a).decision == "allow"
    assert A.review("terminal", {"command": "ssh -l katelyn katelyn 'rm ~/ab/ab.bin'"}, agent=a).decision == "allow"
    assert judge == []


@pytest.mark.parametrize("steps,rm,why", [
    ((_DUMP,), "ssh upstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "upstairs:~/relift-remote/dumps/fe/game.nup"),
    ((_DUMP,), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/other.nup'", "downstairs:~/relift-remote/dumps/fe/other.nup"),
    ((_DUMP,), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/*.nup'", "glob"),
    ((_DUMP,), "ssh downstairs 'rm -f -- ~/$R/dumps/fe/game.nup'", "variable"),
    ((_DUMP,), "ssh downstairs 'rm -rf -- ~/relift-remote/dumps/fe'", "downstairs:~/relift-remote/dumps/fe"),
    ((_DUMP,), "ssh downstairs 'rm -rf -- ~/relift-remote/dumps/fe/game.nup'", "rm -r of it"),
    ((_DUMP,), "ssh downstairs 'rm -f -- /home/x/relift-remote/dumps/fe/game.nup'", "/home/x/relift-remote"),
    (((_DUMP, 1),), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "game.nup"),
    ((_DUMP + "; true",), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "game.nup"),
    ((_DUMP + " || true",), "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "game.nup"),
    (("scp ./out/*.nup downstairs:~/relift-remote/dumps/fe/",),
     "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "game.nup"),
    (("rsync -a out/ downstairs:~/relift-remote/dumps/fe/",),
     "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'", "game.nup"),
    (("ssh downstairs 'mkdir -p ~/relift-remote/run2'",), "ssh downstairs 'rm -rf -- ~/relift-remote/run2'", "run2"),
    ((_DUMP,), "ssh downstairs rm -f ~/relift-remote/dumps/fe/game.nup", "downstairs:/"),
    (("rsync -a katelyn:~/ab/ab.bin ./",), "ssh katelyn 'rm -f ~/ab/ab.bin'", "katelyn:~/ab/ab.bin"),
])
def test_remote_rm_not_proven_stays_with_the_judge(judge, steps, rm, why):
    msgs = _copied(*steps)
    v = A.review("terminal", {"command": rm}, agent=_agent(msgs), cwd=None)
    assert v.decision == "block" and judge
    job = J.check("terminal", {"command": rm}, _agent(msgs), msgs)
    assert job is not None and not job.own and why in job.fact and job.unproven


def test_remote_rm_names_only_the_unproven_target(judge):
    msgs = _copied(_DUMP)
    rm = "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup ~/relift-remote/dumps/fe/b.nup'"
    job = J.check("terminal", {"command": rm}, _agent(msgs), msgs)
    assert not job.own and job.unproven == ["downstairs:~/relift-remote/dumps/fe/b.nup"]
    assert "game.nup" not in job.fact


def test_subagent_copy_counts_for_the_parent(judge):
    root = _agent(task="turn-root3", sid="sess-root3")
    child = _agent(task="sa-0-kid03", sid="sess-kid3")
    child._approval_review_root_session = "sess-root3"
    J.record_tree(child, {"command": _DUMP}, json.dumps({"output": "", "exit_code": 0}))
    rm = "ssh downstairs 'rm -f -- ~/relift-remote/dumps/fe/game.nup'"
    assert A.review("terminal", {"command": rm}, agent=root, cwd=None).decision == "allow"
    assert judge == []
