"""The old ``SessionDB`` seeding calls the fork's tests were written with, over the storage interface."""
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


def append_message(store, session_id, role, content=None, **fields):
    """``SessionDB.append_message``: one message row; returns its row id."""
    return seed_messages(store, session_id, {"role": role, "content": content, **fields})[0]


def create_session(store, session_id, source, **fields):
    """``SessionDB.create_session``."""
    return seed_session(store, session_id, source, **fields)


def get_session(store, session_id):
    """``SessionDB.get_session``: the row dict, or None."""
    return session_row(store, session_id)


def end_session(store, session_id, reason):
    """``SessionDB.end_session``."""
    store.sessions.end(session_id, reason)
