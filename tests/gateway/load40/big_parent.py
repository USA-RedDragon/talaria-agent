"""Synthetic in-place history; only run inside run.sh's isolated driver."""

import json
from pathlib import Path
import sqlite3
import sys

from persistence.sqlite.conversation._store.messages import (
    _display_dedupe_key,
    _display_identity,
)

DB = Path("/work/state/state.db")
TEXT = "The workspace report shows a repeatable measurement for this trial. " * 350
COLUMNS = "session_id role content timestamp tool_calls tool_name tool_call_id reasoning reasoning_content codex_reasoning_items codex_message_items active compacted _compressed_summary display_order display_identity message_uid".split()
INSERT = f"INSERT INTO messages({','.join(COLUMNS)}) VALUES ({','.join(':' + c for c in COLUMNS)})"


def rows(sid, count, active, mib, offset):
    # Complete four-row exchanges. Large tool responses dominate the archive;
    # the live tail must fit the unchanged model context, including tool schemas.
    boundary = count - active
    size = round(mib * 2**20 * 4 / boundary) - 958
    for i in range(count):
        live = int(i >= boundary)
        part = i % 4
        summary = int((i % 512 == 0 and not live) or i == boundary)
        key = f"{sid}-{i // 4}"
        uid = f"call_{key}"
        prompt = "Review the workspace measurements."
        if summary:
            prompt = f"Summary of previous checks through exchange {i // 4}."
        row = dict.fromkeys(COLUMNS)
        row.update(
            session_id=sid,
            role=("user", "assistant", "tool", "assistant")[part],
            timestamp=float(1700000000 + i),
            active=live,
            compacted=1 - live,
            _compressed_summary=summary,
            display_order=offset + i + 1,
            message_uid=f"seed-{sid}-{i}",
            display_kind=None,
            display_metadata=None,
        )
        if part == 0:
            row["content"] = prompt
        elif part == 1:
            row.update(
                content="I will check the report.",
                tool_calls=json.dumps(
                    [
                        dict(
                            id=uid,
                            type="function",
                            function=dict(
                                name="read_file",
                                arguments=json.dumps(dict(path="/work/files/report")),
                            ),
                        )
                    ]
                ),
            )
            row["reasoning"] = row["reasoning_content"] = TEXT[: 40 if live else 120]
            row["codex_reasoning_items"] = json.dumps(
                [
                    dict(
                        type="reasoning",
                        id=f"rs_{key}",
                        summary=[dict(type="summary_text", text=row["reasoning"])],
                    )
                ]
            )
        elif part == 2:
            row.update(
                content=json.dumps(dict(content=TEXT[: 160 if live else size])),
                tool_name="read_file",
                tool_call_id=uid,
            )
        else:
            answer = f"Checked sample {i // 4}. The measurement is stable."
            row.update(
                content=answer,
                codex_message_items=json.dumps(
                    [
                        dict(
                            type="message",
                            role="assistant",
                            id=f"msg_{key}",
                            content=[dict(type="output_text", text=answer)],
                        )
                    ]
                ),
            )
        row["display_identity"] = _display_identity(_display_dedupe_key(None, row))
        yield row


def seed(parent):
    db = sqlite3.connect(DB)
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA cache_size=-65536")
    stats = []
    for n, (count, active, mib) in enumerate(
        [(220252, 512, 942), (32876, 804, 104), (20980, 440, 102)]
        + [(8500, 180 + 64 * i, 25) for i in range(8)]
    ):
        sid = parent if not n else f"archive-{n}"
        if n:
            db.execute(
                "INSERT INTO sessions(id,source,title,started_at) VALUES (?,'cli',?,1700000000)",
                (sid, sid),
            )
        offset = db.execute("SELECT max(id) FROM messages").fetchone()[0]
        from itertools import batched

        for batch in batched(rows(sid, count, active, mib, offset), 2000):
            db.executemany(INSERT, batch)
            db.commit()
        db.execute(
            "UPDATE sessions SET message_count=?,tool_call_count=? WHERE id=?",
            (active, active // 4, sid),
        )
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        actual = db.execute(
            """SELECT count(*),sum(active),sum(compacted),sum(_compressed_summary),sum(length(content)+coalesce(length(tool_calls),0)+coalesce(length(reasoning),0)+coalesce(length(reasoning_content),0)+coalesce(length(codex_reasoning_items),0)+coalesce(length(codex_message_items),0))/1048576.0 FROM messages WHERE session_id=?""",
            (sid,),
        ).fetchone()
        assert (
            actual[:3] == (count, active, count - active)
            and abs(actual[4] / mib - 1) < 0.1
        ), actual
        print(
            "history", n, actual, "DB MiB", DB.stat().st_size / 2**20, file=sys.stderr
        )
        stats.append(actual)
    db.close()
    return stats


if __name__ == "__main__":
    Path("/work/history.json").write_text(json.dumps(seed(sys.argv[1])))
