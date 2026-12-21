"""A carrier's handed-over turn is claimed by the next gateway under the SAME admission id. The relay's pick-up
(``turn_carry._pick_up``) clears the execution stamp of the carrier's turn; when the next gateway claimed the
requeued row first, it must not wipe the stamp of its own claim (a newer generation of the same admission): the
resumed turn then reads as running outside a canonical session, a restart never hands it over, its parked clarify
is not listed by the next gateway and the hard interrupt at the end of the stop cancels it.
"""
import pytest

from gateway import turn_boundary, turn_carry
from tests.fixtures.legacy_seed import admit_session_input, claim_session_input, turn_carry_record
from tests.gateway.test_restart_carry_reraised_prompt import (
    ROUTE, SID, _Gateway, _process_state, _relay, _restart, home)
from tools import clarify_gateway


@pytest.mark.asyncio
async def test_pick_up_after_the_next_gateway_claimed_keeps_the_resumed_turn_canonical(home, monkeypatch):
    gw = _Gateway(home, "g1")
    admit_session_input(home.db, epoch=gw.authority.epoch, principal_id="p", session_id=SID, request_id="r1",
                        payload={"text": "ask"})
    gw.run(claim_session_input(home.db, epoch=gw.authority.epoch, session_id=SID))
    entry = clarify_gateway.register("cq-1", ROUTE, "Pick", ["a", "b"])
    gw.live.controls.register_clarify(SID, gw.row["generation"], entry, timeout_s=1800)
    gw.start(lambda: clarify_gateway.wait_for_response("cq-1", timeout=600))
    await _restart(gw)
    record = turn_carry_record(home.db)

    _process_state(monkeypatch)
    nxt = _Gateway(home, "g2")
    monkeypatch.setattr(nxt.authority, "_schedule", lambda ref: None)
    remote = await _relay(nxt, record)
    row = claim_session_input(home.db, epoch=nxt.authority.epoch, session_id=SID)  # claimed before the pick-up
    turn_boundary.claimed(nxt.authority, SID, row)
    nxt.run(row)
    assert row["admission_id"] == gw.row["admission_id"] and row["generation"] != gw.row["generation"]
    await turn_carry._pick_up(remote)
    assert [t.session_id for t in turn_boundary._turns(nxt.runner)] == [SID], \
        "the pick-up cleared the stamp of the resumed turn's own claim: it reads as outside a canonical session"
