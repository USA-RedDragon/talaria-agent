import pytest

from gateway import resume_admission, session_listing
from persistence.authority.subagents import SubagentState, SubagentWrite
from tests.gateway.test_session_list_scale import busy


@pytest.fixture(autouse=True)
def _fresh():
    resume_admission.reset()
    yield
    resume_admission.reset()


@pytest.mark.parametrize('resuming', [False, True])
def test_unrelated_subagent_writes_leave_a_picker_page_reusable(busy, monkeypatch, resuming):
    authority, peer, _ids = busy
    first = session_listing.stored_picker_sessions(authority, peer, limit=100, picker=True)
    builds = []
    real = session_listing._stored_page
    monkeypatch.setattr(session_listing, '_stored_page', lambda *args, **kwargs:
                        builds.append(1) or real(*args, **kwargs))
    slot = resume_admission.delegations.acquire() if resuming else None
    try:
        for index in range(10):
            authority.persistence.coordination.put_subagent(subagent_id=f'churn-{index}', write=SubagentWrite(
                state=SubagentState.RUNNING, pinned=False, stop_cause=None, owner_pid=1,
                owner_started_at=None, document={}, expires_at=None), expected=None)
            assert session_listing.stored_picker_sessions(authority, peer, limit=100, picker=True) == first
    finally:
        if slot is not None:
            slot.release()
    assert not builds
