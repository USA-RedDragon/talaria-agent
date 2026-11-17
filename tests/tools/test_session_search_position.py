"""session_search read and scroll say where the shown messages sit in the chat."""
import json

import pytest

from tools.session_search_tool import session_search
from tests.fixtures.legacy_seed import append_message, create_session, owner_store


@pytest.fixture
def db(tmp_path):
    d = owner_store(tmp_path)
    create_session(d, "old", "cli", title="Fix split DNS on router")
    ids = [append_message(d, "old", "user" if i % 2 == 0 else "assistant", f"message {i}") for i in range(1, 41)]
    create_session(d, "live", "cli")
    append_message(d, "live", "user", "current chat")
    yield d, ids
    d.close()


def _call(db, **kw):
    store, _ids = db
    return json.loads(session_search(db=store, persistence=store, current_session_id="live", **kw))


def test_scroll_reports_position_in_the_chat(db):
    res = _call(db, session_id="old", around_message_id=db[1][19], window=5)
    assert res["mode"] == "scroll"
    assert res["session_meta"]["title"] == "Fix split DNS on router"
    assert (res["window_start"], res["window_end"], res["total_messages"]) == (15, 25, 40)


def test_scroll_at_the_start_and_end(db):
    first = _call(db, session_id="old", around_message_id=db[1][0], window=5)
    assert (first["window_start"], first["window_end"]) == (1, 6)
    last = _call(db, session_id="old", around_message_id=db[1][-1], window=5)
    assert (last["window_start"], last["window_end"], last["total_messages"]) == (35, 40, 40)


def test_long_read_says_how_many_head_and_tail_messages(db):
    res = _call(db, session_id="old")
    assert res["mode"] == "read" and res["truncated"] is True
    assert (res["head_count"], res["tail_count"], res["message_count"]) == (20, 10, 40)
    assert len(res["messages"]) == 30


def test_short_read_has_no_head_and_tail(db):
    res = _call(db, session_id="live")
    assert res["truncated"] is False and "head_count" not in res
