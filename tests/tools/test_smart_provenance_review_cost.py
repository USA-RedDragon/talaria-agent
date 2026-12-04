"""A smart-approval review costs what changed since the last one, not the whole root chat again.

Every tool call of a subagent is reviewed against its root chat. The review read the root chat's whole stored
transcript (its compression ancestors included) and shell-parsed every command in it each time: about 0.4 CPU
seconds per call for a 4000-message chat, so a gateway running many subagents spent most of its steady CPU
there. A root chat that did not change since the last review is not read again, and a command is parsed once."""

from __future__ import annotations

import shlex

import pytest

from tests.fixtures.storage_seed import seed_messages, seed_session
from tools import approval_automode as A
from tools.delegate_tool import _bind_approval_review_root

ACTION = ("terminal", {"command": "cd ~/Projects/x && make test"})


@pytest.fixture()
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "root", "cli")
        seed_messages(store, "root", {"role": "user", "content": "Fix the build in ~/Projects/x"},
                      {"role": "assistant", "content": "Starting a subagent for it."})
        yield store


@pytest.fixture(autouse=True)
def judge():
    prompts = []
    A.set_complete_override(lambda stage, system, user, max_tokens: prompts.append(user) or "<block>no</block>")
    yield prompts
    A.set_complete_override(None)


class _Agent:
    def __init__(self, session_id, db=None, messages=None):
        self.session_id = session_id
        self.persistence = db
        self._approval_review_messages = messages


def _child(root, db):
    child = _Agent("root-child", db, [{"role": "user", "content": "Run the tests"}])
    _bind_approval_review_root(child, root, "Run the tests")
    child._delegate_depth = 1
    return child


def _count_reads(monkeypatch, db):
    reads = []
    messages = db.messages
    original = type(messages).read_conversation

    def counted(self, *args, **kwargs):
        reads.append(args[0] if args else kwargs.get("session_id"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(messages), "read_conversation", counted)
    return reads


def test_unchanged_root_chat_is_not_read_again(db, monkeypatch, tmp_path):
    root = _Agent("root", db, [])
    child = _child(root, db)
    reads = _count_reads(monkeypatch, db)
    A.review(*ACTION, agent=child, cwd=str(tmp_path))
    A.review(*ACTION, agent=child, cwd=str(tmp_path))
    A.review(*ACTION, agent=child, cwd=str(tmp_path))
    assert len(reads) == 1


def test_a_new_root_message_is_seen_by_the_next_review(db, monkeypatch, judge, tmp_path):
    root = _Agent("root", db, [])
    child = _child(root, db)
    A.review(*ACTION, agent=child, cwd=str(tmp_path))
    seed_messages(db, "root", {"role": "user", "content": "also run the lint in ~/Projects/x"})
    A.review(*ACTION, agent=child, cwd=str(tmp_path))
    assert "also run the lint" in judge[-1].split("<action>")[0]


def test_the_cached_root_transcript_is_never_shared_mutable(db, tmp_path):
    root = _Agent("root", db, [])
    child = _child(root, db)
    first = A.root_messages_of(child)
    first.append({"role": "user", "content": "injected by a caller"})
    first[0]["content"] = "changed by a caller"
    again = A.root_messages_of(child)
    assert all(m.get("content") != "injected by a caller" for m in again)
    assert again[0]["content"] == "Fix the build in ~/Projects/x"


def test_a_command_is_shell_parsed_once(monkeypatch):
    calls = []
    real = shlex.split
    monkeypatch.setattr(A.shlex, "split", lambda *a, **k: calls.append(a) or real(*a, **k))
    command = "cd ~/Projects/once-only && git clone https://example.com/a/b && make -j8"
    first = A._segments(command)
    first[0].append("mutated")
    second = A._segments(command)
    assert "mutated" not in second[0]
    assert len(calls) == 3  # three segments, parsed by the first call only


def test_the_read_only_check_lexes_a_command_once(monkeypatch):
    made = []
    real = shlex.shlex
    monkeypatch.setattr(A.shlex, "shlex", lambda *a, **k: made.append(a) or real(*a, **k))
    command = "git -C ~/Projects/lex-once log --oneline -5 | head"
    assert A.is_read_only_command(command) and A.is_read_only_command(command)
    assert len(made) == 1


def test_a_user_text_is_scanned_for_grants_once(monkeypatch):
    from tools import approval_chat_grants as G
    scans = []
    real = G.sources_in
    monkeypatch.setattr(G, "sources_in", lambda text: scans.append(text) or real(text))
    text = "You may run code from github.com/example/scan-once in this chat."
    first = G.events_of_text(text)
    assert first == G.events_of_text(text) and first
    first.append(("withdraw", None))
    assert ("withdraw", None) not in G.events_of_text(text)
    assert len(scans) == 1
