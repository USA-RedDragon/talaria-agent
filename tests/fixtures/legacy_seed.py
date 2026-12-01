"""The old ``SessionDB`` seeding calls the fork's tests were written with, over the storage interface."""
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


def append_message(store, session_id, role, content=None, *, authorship=None, **fields):
    """``SessionDB.append_message``: one message row; returns its row id. ``authorship`` goes into
    ``display_metadata`` as the store keeps it."""
    if authorship is not None:
        from agent.authorship import metadata
        fields["display_metadata"] = metadata(authorship, fields.get("display_metadata"))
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
    from gateway.session_authority import admission_row
    record, _created = store.admissions.admit(**fields)
    return admission_row(record)


def claim_session_input(store, *, epoch, session_id):
    """The claimed admission as the old row dict (``admission_id``, ``generation``...)."""
    from gateway.session_authority import admission_row
    row = admission_row(store.admissions.claim(epoch=epoch, session_id=session_id))
    if row is not None and row.get('resume') is None:
        row.pop('resume', None)
    return row


def settle_session_input(store, **fields):
    from gateway.session_authority import admission_row
    return admission_row(store.admissions.settle(**fields))


def get_session_admission(store, *, admission_id):
    from gateway.session_authority import admission_row
    return admission_row(store.admissions.get(admission_id=admission_id))


def hand_off_session_input(store, **fields):
    from gateway.session_authority import admission_row
    return admission_row(store.admissions.hand_off(**fields))


def resume_record(store, *, admission_id):
    return store.admissions.resume_record(admission_id=admission_id)


def resume_records(store):
    return dict(store.admissions.resume_records())


def recover_session_inputs(store, *, epoch, keep_epoch=None):
    return store.admissions.recover(epoch=epoch, keep_epoch=keep_epoch)


def begin_turn_carry(store, *, epoch, record):
    return store.runtime.begin_turn_carry(epoch=epoch, record=record)


def turn_carry_record(store):
    return store.runtime.turn_carry_record()


def list_session_admissions(store, *, session_id, pending_only=True):
    from gateway.session_authority import admission_row
    return [admission_row(r) for r in store.admissions.list(session_id=session_id, pending_only=pending_only)]
