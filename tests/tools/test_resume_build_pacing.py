"""After a takeover the handed-off subagents are rebuilt a few at a time, not all at once.

Each rebuild reads the child's whole stored transcript, its route and config and builds an agent; a gateway that
adopted a dozen units rebuilt them all in the same second, which held the new gateway at about a core and kept the
store's writer busy while its listener came up (the health probe timed out). At most ``RESUME_BUILDS_AT_ONCE``
rebuilds run together; the rest wait their turn."""

import threading
import time

from tools import delegate_tool_handoff as H


def test_one_rebuild_runs_at_a_time(monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()

    def build():
        with H.resume_build_slot():
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1

    threads = [threading.Thread(target=build) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert peak[0] == H.RESUME_BUILDS_AT_ONCE == 1


def test_the_rebuilds_are_paced(monkeypatch):
    paced = []
    monkeypatch.setattr(H, "_resume_pacer", lambda: type("P", (), {"pace": lambda self: paced.append(1)})())
    unit = H._ResumedUnit({"delegation_id": "d2", "goals": ["a", "b"], "kept": {},
                           "handoff": {"version": H._SPEC_VERSION,
                                       "children": {"0": {"goal": "a"}, "1": {"goal": "b"}}}})
    monkeypatch.setattr(unit, "_answered_entry", lambda i, spec, db: None)
    monkeypatch.setattr(unit, "_build", lambda i, spec, parent, db: (_ for _ in ()).throw(H._NotResumable("x")))
    unit.run()
    assert len(paced) == 2


def test_a_unit_rebuilds_its_children_inside_a_slot(monkeypatch):
    entered = []

    class Slot:
        def __enter__(self):
            entered.append(1)

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(H, "resume_build_slot", lambda: Slot())
    unit = H._ResumedUnit({"delegation_id": "d1", "goals": ["g"], "kept": {},
                           "handoff": {"version": H._SPEC_VERSION, "children": {"0": {"goal": "g"}}}})
    monkeypatch.setattr(unit, "_answered_entry", lambda i, spec, db: None)
    monkeypatch.setattr(unit, "_build", lambda i, spec, parent, db: (_ for _ in ()).throw(H._NotResumable("x")))
    unit.run()
    assert entered == [1]
