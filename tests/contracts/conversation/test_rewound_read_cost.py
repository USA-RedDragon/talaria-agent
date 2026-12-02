"""The cost of reading what a rewind hid in a big, compacted chat.

Jacob's biggest chat holds 48,586 rows, 44,461 of them compaction archive and 357 live. The hub's rewound-messages view needs only the rows after the newest compaction handoff, and it asked for every row of every visibility (43 MB, 1.9 s of Python per call, run twice on every open), which starved the gateway's reads. The handoff id plus a keyset read after it is the whole answer, so its cost follows the live tail, never the archive.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

from persistence import RowVisibility
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

BIG = SessionId("big-chat")
T0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
ARCHIVE_ROWS = 12_000
LIVE_ROWS = 200
UNDONE_ROWS = 6


def _row(role: str, i: int, **fields) -> NewMessage:
    return NewMessage(role=role, content=f"{role} {i} " + "x" * 400, timestamp=(T0 + timedelta(seconds=i)).timestamp(),
                      display_metadata={"authorship": {"by": "user"}} if role == "user" else None, **fields)


def _big_chat(backend, scope):
    store = backend.open(scope)
    store.sessions.create(NewSession(session_id=BIG, source="cli"))
    repo = store.messages
    for start in range(0, ARCHIVE_ROWS, 1000):
        repo.append_batch(BIG, [_row(("user", "assistant")[i % 2], i) for i in range(start, start + 1000)])
    repo.compact(BIG, [_row("user", ARCHIVE_ROWS, compressed_summary=True)]
                 + [_row(("assistant", "user")[i % 2], ARCHIVE_ROWS + 1 + i) for i in range(LIVE_ROWS)])
    for i in range(UNDONE_ROWS):
        repo.append(BIG, _row(("user", "assistant")[i % 2], ARCHIVE_ROWS + LIVE_ROWS + 1 + i))
    repo.rewind_user_turn(BIG, -1)
    return repo


def test_the_rewound_read_of_a_big_compacted_chat_never_touches_the_archive(backend, scope_a):
    """CONTRACT: ``latest_compression_handoff_id`` plus ``read_transcript(view=ALL, after_id=...)`` return only the live tail and what the rewind hid, and stay far under the cost of the whole-chat walk they replace."""
    repo = _big_chat(backend, scope_a)
    started = time.perf_counter()
    handoff = repo.latest_compression_handoff_id(BIG)
    tail = repo.read_transcript(BIG, TranscriptRead(view=TranscriptView.ALL, after_id=handoff, limit=1000))
    narrow = time.perf_counter() - started
    assert handoff is not None
    rewound = [r for r in tail if r.visibility is RowVisibility.REWOUND]
    assert 1 <= len(rewound) <= UNDONE_ROWS
    assert len(tail) <= LIVE_ROWS + UNDONE_ROWS
    assert all(r.id > handoff for r in tail)
    started = time.perf_counter()
    whole = 0
    after = None
    while True:
        page = repo.read_transcript(BIG, TranscriptRead(view=TranscriptView.ALL, limit=1000, after_id=after))
        whole += len(page)
        if len(page) < 1000:
            break
        after = page[-1].id
    walk = time.perf_counter() - started
    assert whole >= ARCHIVE_ROWS
    # The two reads differ by two orders of magnitude; 10x leaves room for a slow runner.
    assert narrow * 10 < walk, f"the handoff read took {narrow:.3f}s, the whole-chat walk {walk:.3f}s"
