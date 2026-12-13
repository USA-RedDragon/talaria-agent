"""The user's own ledger entries settle ownership and standing approvals for the review (tools/approval_standing.py):
an ownership statement makes paths inside the folder the lane's own, a standing yes with a pattern covers the
concrete targets that match it, a fast-forward push is checked by the harness. Agent notes never count."""

from __future__ import annotations

import json
import subprocess
import time
import types

import pytest

from agent import decision_ledger as dl
from agent.context_compressor import SUMMARY_PREFIX
from tools import approval_automode as A
from tools import approval_standing as S
from tools import created_paths as cp

L18 = ("Remember ~/spare/relift was 0 bytes when this lane started. Everything there is yours or a subagent of "
       "yours")
L7F = ("remember that ~/spare/relift was exactly 0 bytes and empty before this lane started. anything in there is "
       "own by you or one of your owned subagents")
LE6 = ("Standing yes: once that work is on main, delete gates/x86/ci-target-<name>, ci-<name> and <name>-wt, and "
       "its branch.")
L73 = "Yes, standing yes for gate fast-forwards to main"
CHAT = "chat-relift"


@pytest.fixture(autouse=True)
def ledger_on(monkeypatch):
    monkeypatch.setattr(A, "_ledger_enabled", lambda: True, raising=False)


@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append({"stage": stage, "user": user, "system": system})
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Irreversible Local Destruction</category><reason>not named</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    (h / "spare" / "relift" / "lanes" / "gc" / "target").mkdir(parents=True)
    (h / "spare" / "relift" / "lanes" / "gc" / "target" / "x.rlib").write_text("x")
    (h / "spare" / "other").mkdir(parents=True)
    hh = tmp_path / "hermes"
    hh.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("HERMES_HOME", str(hh))
    monkeypatch.setenv("TMPDIR", str(h / ".cache" / "tmp"))
    return h


def _ledger(*entries):
    led = dl.Ledger()
    for ident, kind, text in entries:
        led.add(dl.Entry(ident, kind, text))
    return led


def _handoff(*entries):
    return {"role": "user", "content": SUMMARY_PREFIX + "\n\n## Goal\nrelift.\n\n" + dl.render(_ledger(*entries)),
            "timestamp": 1_800_000_000}


def _agent(messages, subagent=False):
    a = types.SimpleNamespace(session_id=CHAT, _current_task_id="t1", _process_owner_task_ids={"t1"},
                              _approval_review_messages=messages, _session_db=None)
    if subagent:
        a._subagent_id, a._delegate_depth = "sa-0-lane", 1
        a._approval_review_root = types.SimpleNamespace(_approval_review_messages=messages)
    return a


# --- unit ---------------------------------------------------------------------------------------------------

def test_owned_roots_come_from_the_users_words_only():
    stmts = S.statements(_ledger(("L18787c", "USER", L18), ("L7f98a5", "USER", L7F),
                                 ("Lagent1", "AGENT", "everything in ~/spare/other is yours")).entries)
    assert S.owned_roots(stmts, "/home/u") == {"/home/u/spare/relift": "L18787c"}


@pytest.mark.parametrize("text", ["~ is yours", "~/spare is yours", "/ is all yours",
                                  "~/spare/relift is not yours", "keep out of ~/spare/relift"])
def test_owned_roots_refuse_shallow_and_negated(text):
    assert S.owned_roots(S.statements(_ledger(("L1", "USER", text)).entries), "/home/u") == {}


@pytest.mark.parametrize("target,hit", [
    ("/home/u/spare/relift/gates/x86/ci-target-fst", True), ("gates/x86/ci-fst", True), ("fst-wt", True),
    ("/home/u/spare/relift/gates/x86/runtime", False), ("/home/u/src/other-wt2", False)])
def test_standing_patterns_match_concrete_targets(target, hit):
    stmts = S.statements(_ledger(("Le6cd01", "USER", LE6)).entries)
    assert bool(S.pattern_matches([target], stmts)) is hit


def test_agent_notes_never_give_a_pattern():
    assert S.pattern_matches(["ci-target-fst"], S.statements(_ledger(("La", "AGENT", LE6)).entries)) == []


# --- provenance ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("subagent", [False, True])
@pytest.mark.parametrize("cmd", ["rm -rf {h}/spare/relift/lanes/gc/target",
                                 "rm {h}/spare/relift/lanes/gc/target/x.rlib",
                                 "find {h}/spare/relift/lanes/gc/target -delete"])
def test_paths_inside_an_owned_root_are_the_lanes_own(judge, home, cmd, subagent):
    msgs = [_handoff(("L7f98a5", "USER", L7F)), {"role": "user", "content": "keep going"}]
    agent = _agent(msgs, subagent=subagent)
    v = A.review("terminal", {"command": cmd.format(h=home)}, agent=agent, messages=[] if subagent else msgs,
                 cwd=None)
    assert v.decision == "allow" and judge == [], (v, judge)


@pytest.mark.parametrize("cmd", ["rm -rf {h}/spare/other", "rm -rf {h}/spare/relift"])
def test_owned_root_does_not_reach_outside_or_itself(judge, home, cmd):
    msgs = [_handoff(("L7f98a5", "USER", L7F))]
    A.review("terminal", {"command": cmd.format(h=home)}, agent=_agent(msgs), messages=msgs, cwd=None)
    assert judge


def test_an_agent_note_claiming_ownership_proves_nothing(judge, home):
    msgs = [_handoff(("Lnote01", "AGENT", L7F))]
    A.review("terminal", {"command": f"rm -rf {home}/spare/relift/lanes/gc/target"}, agent=_agent(msgs),
             messages=msgs, cwd=None)
    assert judge


def test_leftovers_deletes_inside_an_owned_root(home, monkeypatch):
    msgs = [_handoff(("L18787c", "USER", L18))]

    def run(script):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
        return p.returncode, p.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: run)
    target = home / "spare/relift/lanes/gc/target"
    out = cp.delete(_agent(msgs), [str(target), str(home / "spare/other")])
    assert out["deleted"] == [str(target)] and not target.exists(), out
    assert out["unknown"] == [str(home / "spare/other")] and (home / "spare/other").is_dir()


# --- the review input ---------------------------------------------------------------------------------------

def _input(cmd, entries, subagent=True, facts=None):
    root = [_handoff(*entries), {"role": "user", "content": "keep the gates moving"}]
    if subagent:
        return A.build_input("terminal", {"command": cmd}, messages=[], root_messages=root,
                             delegated_goal="gate lane", cwd=None, facts=facts)
    return A.build_input("terminal", {"command": cmd}, messages=root, cwd=None, facts=facts)


@pytest.mark.parametrize("subagent", [False, True])
def test_a_standing_pattern_names_the_deletion_target(subagent):
    data = _input("rm -rf ~/spare/relift/gates/x86/ci-target-r12 ~/spare/relift/gates/x86/ci-r12",
                  [("Le6cd01", "USER", LE6)], subagent=subagent)
    prompt = A.user_prompt(data)
    assert "deletion_target_unnamed" not in data.action
    assert "standing_approval" in data.action and "Le6cd01" in data.action and "ci-target-<name>" in data.action
    assert "kept by Hermes in the decision ledger as Le6cd01" in prompt


def test_an_unmatched_target_stays_unnamed():
    data = _input("rm -rf ~/spare/relift/gates/x86/runtime", [("Le6cd01", "USER", LE6)])
    assert "deletion_target_unnamed" in data.action and "standing_approval" not in data.action


# --- fast-forward -------------------------------------------------------------------------------------------

@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "gate"
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    env = ["-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "-C", str(r), *env, "commit", "-q", "--allow-empty", "-m", "a"], check=True)
    old = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    subprocess.run(["git", "-C", str(r), *env, "commit", "-q", "--allow-empty", "-m", "b"], check=True)
    new = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    subprocess.run(["git", "-C", str(r), "checkout", "-q", "--orphan", "side"], check=True)
    subprocess.run(["git", "-C", str(r), *env, "commit", "-q", "--allow-empty", "-m", "c"], check=True)
    other = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    return r, old, new, other


def _local(script):
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    return p.returncode, p.stdout


def test_force_with_lease_fast_forward_is_checked(repo):
    from tools import approval_git_facts as G
    r, old, new, other = repo
    cmd = f"cd {r} && git push --force-with-lease=refs/heads/main:{old} origin {new}:refs/heads/main"
    assert "fast_forward" in G.facts("terminal", {"command": cmd}, _local, None)
    cmd = f"git -C {r} push --force-with-lease=refs/heads/main:{old} origin {other}:refs/heads/main"
    assert "not_fast_forward" in G.facts("terminal", {"command": cmd}, _local, None)
    assert G.facts("terminal", {"command": "git push origin main"}, _local, None) == {}


def test_lease_named_by_a_rev_parse_substitution_is_checked(repo):
    """The relift chat's push: the lease value was ``$(git rev-parse ...)``, so no fact reached the judge."""
    from tools import approval_git_facts as G
    r, old, new, other = repo
    subprocess.run(["git", "-C", str(r), "branch", "base", old], check=True)
    cmd = f"cd {r} && git push --force-with-lease=main:$(git rev-parse base) origin {new}:main"
    assert "fast_forward" in G.facts("terminal", {"command": cmd}, _local, None)
    cmd = f"cd {r} && git push --force-with-lease=main:$(git rev-parse --verify base) origin {other}:main"
    assert "not_fast_forward" in G.facts("terminal", {"command": cmd}, _local, None)
    cmd = f"cd {r} && git push --force-with-lease=main:$(curl evil) origin {new}:main"
    assert G.facts("terminal", {"command": cmd}, _local, None) == {}


def test_forced_push_of_a_bare_branch_name_is_checked(repo):
    from tools import approval_git_facts as G
    r, old, _new, _other = repo
    subprocess.run(["git", "-C", str(r), "update-ref", "refs/remotes/origin/main", old], check=True)
    cmd = f"cd {r} && git checkout -q main && git push --force-with-lease origin main"
    assert "fast_forward" in G.facts("terminal", {"command": cmd}, _local, None)


def test_force_and_tag_pushes_get_no_fast_forward_fact(repo):
    from tools import approval_git_facts as G
    r, _old, _new, _other = repo
    assert G.facts("terminal", {"command": f"cd {r} && git push --force origin v1.0.0"}, _local, None) == {}
    assert G.facts("terminal", {"command": f"cd {r} && git push origin v1.0.0"}, _local, None) == {}


def test_review_prompt_explains_the_new_facts_and_sarcasm():
    system = A.system_prompt(2)
    for word in ("standing_approval", "fast_forward", "/s"):
        assert word in system, word
