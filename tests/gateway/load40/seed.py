from pathlib import Path
import sys

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from tests.fixtures.storage_seed import seed_messages, seed_session

store = SessionStore(Path("/work/state/sessions"), GatewayConfig())
for n in range(210):
    sid = f"chat-{n}"
    seed_session(store.persistence, sid, "cli", title=f"Draft {n}")
    seed_messages(store.persistence, sid, {"role": "user", "content": f"question {n}"})
if "--picker" in sys.argv:
    import asyncio
    from types import SimpleNamespace
    from gateway.owner_identity import host_owner_subject
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: None,
        _adapter_for_source=lambda source: None,
    )
    authority = asyncio.run(
        initialize_session_authority(
            runner, profile_id="/work/state", instance_id="seed"
        )
    )
    actor = SessionActor(
        host_owner_subject(),
        authority.profile_id,
        frozenset({"session:read", "session:create"}),
        "seed",
    )
    for n in range(1813):
        ref = create_local_session(
            authority,
            actor,
            {
                "request_id": f"stored-{n}",
                "source": "gui",
                "cwd": "/work/files",
                "model": "fixture",
                "toolsets": [],
            },
        )
        authority.sessions.pop(ref.session_id)
        authority.persistence.sessions.set_title(ref.session_id, f"Stored chat {n}")
        seed_messages(
            authority.persistence,
            ref.session_id,
            {"role": "user", "content": f"Which update for {n}?"},
            {"role": "assistant", "content": f"Draft {n}."},
        )
        if n < 1809:
            authority.persistence.sessions.end(ref.session_id, "cli_exit")
    authority.persistence.close()
store.close_all_db_handles()
if "--acceptance" in sys.argv:
    import acceptance

    acceptance.seed()

if "--picker" in sys.argv and "--big-parent" not in sys.argv:
    import sqlite3
    from big_parent import DB, catalog

    with sqlite3.connect(DB) as db:
        catalog(db)
        db.executemany(
            "UPDATE sessions SET source='tool' WHERE id=?",
            ((f"stub-{i}",) for i in range(13873)),
        )
        assert (
            db.execute("SELECT count(*) FROM sessions WHERE source!='tool'").fetchone()[
                0
            ]
            == 2023
        )
    db.close()
