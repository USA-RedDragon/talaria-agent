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


def owner_store(home):
    """``SessionDB(db_path=home / "state.db")`` as a context manager: the profile's storage interface handle."""
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=home))


def begin_runtime_epoch(store, *, instance_id):
    return store.runtime.begin_epoch(instance_id=instance_id)


def admit_session_input(store, **fields):
    record, _created = store.admissions.admit(**fields)
    return record


def claim_session_input(store, *, epoch, session_id):
    """The claimed admission as the old row dict (``admission_id``, ``generation``...)."""
    from gateway.session_authority import admission_row
    return admission_row(store.admissions.claim(epoch=epoch, session_id=session_id))


def settle_session_input(store, **fields):
    return store.admissions.settle(**fields)
