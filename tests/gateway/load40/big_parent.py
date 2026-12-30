"""Synthetic in-place history; only run inside run.sh's isolated driver."""

import json
from pathlib import Path
import sqlite3
import time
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


def catalog(db):
    from datetime import datetime
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource

    def missing(table, target):
        return target - db.execute("SELECT count(*) FROM " + table).fetchone()[0]

    total = missing("sessions", 15896)
    db.executemany(
        "INSERT INTO sessions(id,source,title,started_at) VALUES (?,'cli',?,?)",
        ((f"stub-{i}", f"Stored draft {i}", 1700000000 + i) for i in range(total)),
    )
    db.executemany(
        "INSERT INTO state_meta(key,value) VALUES (?,?)",
        (
            (
                f"gateway_chat_labels:local::seed-{i}",
                json.dumps([f"Stored draft {i}", None]),
            )
            for i in range(missing("state_meta", 47845))
        ),
    )
    db.executemany(
        """INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,payload_json,payload_digest,intent,status,outcome) VALUES (?,?,'local',?,'[]','{}','seed','queue','terminal','completed')""",
        (
            (f"adm-{i}", f"req-{i}", f"stub-{i % total}")
            for i in range(missing("session_admissions", 58378))
        ),
    )
    now = datetime(2026, 12, 28)

    def routes():
        for i in range(missing("gateway_routing", 5440)):
            key = f"local:user:seed-{i}"
            entry = SessionEntry(
                key,
                f"stub-{i}",
                now,
                now,
                platform=Platform.LOCAL,
                origin=SessionSource(
                    platform=Platform.LOCAL, chat_id=f"seed-{i}", user_id="local"
                ),
            )
            yield ("/work/state/sessions", key, json.dumps(entry.to_dict()), 1798416000)

    db.executemany(
        "INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES (?,?,?,?)",
        routes(),
    )
    print(
        "seed counts",
        {
            name: db.execute("SELECT count(*) FROM " + name).fetchone()[0]
            for name in (
                "sessions",
                "async_delegations",
                "state_meta",
                "gateway_routing",
                "session_admissions",
                "delegation_result_inbox",
                "resumable_subagents",
            )
        },
        file=sys.stderr,
    )


def finished_children(db, parent):
    origin = (
        db.execute("SELECT session_key FROM sessions WHERE id=?", (parent,)).fetchone()[
            0
        ]
        or parent
    )
    offset = db.execute("SELECT max(id) FROM messages").fetchone()[0]
    now = int(time.time())
    for n in range(5000):
        child = f"historical-{n}"
        agent = f"sa-0-{n:06x}"
        delegation = f"archive-job-{n}"
        goal = f"Check the workspace report for trial {n}."
        start = now - (5000 - n) * 150
        end = start + 124
        cfg = json.dumps(
            dict(_delegate_from=parent, _subagent_id=agent, _delegate_goal=goal)
        )
        db.execute(
            """INSERT INTO sessions(id,source,parent_session_id,model,model_config,started_at,ended_at,end_reason,message_count)
               VALUES (?,'subagent',?,'claude-sonnet-4-5',?,?,?,'completed',124)""",
            (child, parent, cfg, start, end),
        )
        record = dict(
            subagent_id=agent,
            session_id=child,
            parent_session_id=parent,
            delegation_id=delegation,
            goal=goal,
            status="completed",
            summary="Check finished.",
        )
        if n >= 5000 - 4312:
            db.execute(
                """INSERT INTO resumable_subagents(subagent_id,state,record_json,created_at,updated_at)
                   VALUES (?,'completed',?,?,?)""",
                (agent, json.dumps(record), start, end),
            )
        if n >= 5000 - 72:
            db.execute(
                """INSERT INTO async_delegations(delegation_id,origin_session,origin_session_id,origin_ui_session_id,parent_session_id,state,dispatched_at,completed_at,updated_at,delivery_state,delivered_at,result_json,event_json,task_json)
                   VALUES (?,?,?,?,?,'completed',?,?,?,'delivered',?,?,?,?)""",
                (
                    delegation,
                    origin,
                    parent,
                    parent,
                    parent,
                    start,
                    end,
                    end,
                    end,
                    json.dumps(dict(results=[record])),
                    json.dumps(
                        dict(
                            type="async_delegation",
                            status="completed",
                            delegation_id=delegation,
                        )
                    ),
                    json.dumps(dict(tasks=[dict(goal=goal)])),
                ),
            )
        batch = []
        for i in range(124):
            role = "assistant" if i % 2 else "user"
            text = (
                f"Trial {n}, sample {i // 2}: the measurement is stable."
                if i % 2
                else goal
            )
            identity = _display_identity(
                (role, text, float(start + i), None, None, None)
            )
            offset += 1
            batch.append(
                (child, role, text, start + i, identity, offset, f"{child}-{i}")
            )
        db.executemany(
            "INSERT INTO messages(session_id,role,content,timestamp,display_identity,display_order,message_uid) VALUES (?,?,?,?,?,?,?)",
            batch,
        )
        if n % 25 == 24:
            db.commit()
    # Inbox snapshots outlive their jobs. Assign the four fleet-wide receipts
    # to an inactive chat: a parent reminder would induce an extra model call.
    db.executemany(
        """INSERT INTO delegation_result_inbox(parent_session_id, delegation_id, state, completed_at, result_json)
             VALUES ('chat-0',?,'completed',?,?)""",
        [
            (
                f"old-inbox-{i}",
                now - 500 + i,
                json.dumps(dict(results=[dict(summary="Archived check.")])),
            )
            for i in range(4)
        ],
    )
    assert db.execute("SELECT count(*) FROM delegation_result_inbox").fetchone()[0] == 4
    catalog(db)
    if "--picker" in sys.argv:
        db.execute(
            "UPDATE sessions SET source='tool' WHERE id GLOB 'stub-*' OR id GLOB 'archive-*'"
        )
        assert (
            db.execute(
                "SELECT count(*) FROM sessions WHERE source NOT IN ('tool','subagent')"
            ).fetchone()[0]
            == 2024
        )
        assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 15896
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    print("finished children DB MiB", DB.stat().st_size / 2**20, file=sys.stderr)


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
    if "--finished" in sys.argv:
        finished_children(db, parent)
    db.close()
    return stats


if __name__ == "__main__":
    Path("/work/history.json").write_text(json.dumps(seed(sys.argv[1])))
