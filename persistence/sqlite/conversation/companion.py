"""Lightweight read-only SQLite reader for companion conversation projections."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterator, Mapping

from persistence.conversation.companion import (
    USER_SOURCES,
    CompanionHistoryRow,
    CompanionMessage,
    CompanionPeer,
    CompanionReader,
    CompanionRecentChat,
    CompanionSkillLoad,
)

from .._backend import translated

_MARKS = ",".join("?" for _ in USER_SOURCES)


def _user_words(content: str | None, kind: str | None, metadata: str | None) -> bool:
    """Explicit user authorship wins; old rows must have no display kind or notice prefix."""
    try:
        meta = json.loads(metadata) if metadata else {}
    except (TypeError, ValueError):
        meta = {}
    authorship = meta.get("authorship") if isinstance(meta, dict) else None
    if isinstance(authorship, dict):
        return authorship.get("by") == "user"
    text = (content or "").lstrip() if isinstance(content, str) else ""
    return not kind and bool(text) and text[0] not in "[<"


def _human_only(cols: set[str], alias: str = "") -> str:
    """Skip sessions marked synthetic when model configuration is available."""
    if "model_config" not in cols:
        return ""
    col = f"{alias}model_config"
    return (f" AND COALESCE(json_extract(CASE WHEN json_valid({col}) THEN {col} END, "
            "'$.synthetic'), 0) = 0")


def _session_columns(conn: sqlite3.Connection) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}


class SQLiteCompanionReader(CompanionReader):
    def __init__(self, db_path: Path):
        self._db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        uri = self._db_path.absolute().as_uri()
        with translated(), closing(sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=30)) as conn:
            yield conn

    def recent_chats(self, since: float, *, after: Mapping[str, int], per_chat: int) -> list[CompanionRecentChat]:
        out = []
        with self._connect() as conn:
            human_only = _human_only(_session_columns(conn))
            rows = conn.execute(
                f"SELECT id, title FROM sessions WHERE source IN ({_MARKS}) AND archived = 0 "
                f"AND hidden = 0{human_only} AND last_activity_at >= ? ORDER BY last_activity_at",
                (*USER_SOURCES, since)).fetchall()
            for session_id, title in rows:
                msgs = [
                    CompanionMessage(mid, content, ts)
                    for mid, content, ts, kind, meta in conn.execute(
                        "SELECT id, content, timestamp, display_kind, display_metadata FROM "
                        "messages WHERE session_id = ? AND role = 'user' AND id > ? "
                        "AND timestamp >= ? ORDER BY id",
                        (session_id, int(after.get(session_id) or 0), since))
                    if _user_words(content, kind, meta)]
                if not msgs:
                    continue
                reply = conn.execute(
                    "SELECT content FROM messages WHERE session_id = ? AND role = 'assistant' "
                    "AND content IS NOT NULL AND content != '' ORDER BY id DESC LIMIT 1",
                    (session_id,)).fetchone()
                out.append(CompanionRecentChat(session_id, title or session_id, tuple(msgs[-per_chat:]),
                                               msgs[-1].id, reply[0] if reply else None))
        return out

    def user_messages_since(self, session_id: str, since: float) -> list[CompanionMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, content, timestamp, display_kind, display_metadata FROM messages "
                "WHERE session_id = ? AND role = 'user' AND timestamp > ? ORDER BY id",
                (session_id, since)).fetchall()
        return [CompanionMessage(mid, content, ts) for mid, content, ts, kind, meta in rows
                if _user_words(content, kind, meta)]

    def user_history(self, since: float) -> list[CompanionHistoryRow]:
        with self._connect() as conn:
            cols = _session_columns(conn)
            folder = "COALESCE(s.git_repo_root, s.cwd)" if {"cwd", "git_repo_root"} <= cols else "NULL"
            human_only = _human_only(cols, "s.")
            rows = conn.execute(
                f"SELECT s.id, s.title, {folder}, m.id, m.content, m.timestamp, m.display_kind, "
                "m.display_metadata FROM messages m JOIN sessions s ON s.id = m.session_id "
                f"WHERE s.source IN ({_MARKS}) AND s.hidden = 0{human_only} "
                "AND m.role = 'user' AND m.timestamp >= ? ORDER BY m.id", (*USER_SOURCES, since)).fetchall()
        return [CompanionHistoryRow(sid, title or sid, path or "", CompanionMessage(mid, content, ts))
                for sid, title, path, mid, content, ts, kind, meta in rows
                if _user_words(content, kind, meta)]

    def skill_loads(self, since: float) -> list[CompanionSkillLoad]:
        with self._connect() as conn:
            if "tool_calls" not in {row[1] for row in conn.execute("PRAGMA table_info(messages)")}:
                return []
            human_only = _human_only(_session_columns(conn), "s.")
            rows = conn.execute(
                "SELECT m.session_id, m.tool_calls, m.timestamp FROM messages m "
                "JOIN sessions s ON s.id = m.session_id "
                f"WHERE s.source IN ({_MARKS}) AND s.hidden = 0{human_only} "
                "AND m.role = 'assistant' AND m.tool_calls LIKE '%skill_view%' "
                "AND m.timestamp >= ? ORDER BY m.id", (*USER_SOURCES, since)).fetchall()
        out = []
        for sid, calls, ts in rows:
            try:
                parsed = json.loads(calls or "[]")
            except ValueError:
                continue
            for call in parsed if isinstance(parsed, list) else []:
                fn = (call or {}).get("function") or {}
                if fn.get("name") != "skill_view":
                    continue
                try:
                    name = json.loads(fn.get("arguments") or "{}").get("name")
                except (ValueError, AttributeError):
                    continue
                if isinstance(name, str) and name.strip():
                    out.append(CompanionSkillLoad(sid, name.strip().split("/")[-1], ts))
        return out

    def last_user_at(self, session_id: str) -> float | None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT content, timestamp, display_kind, display_metadata FROM messages "
                "WHERE session_id = ? AND role = 'user' ORDER BY id DESC LIMIT 200",
                (session_id,)).fetchall()
        return next((ts for content, ts, kind, meta in rows if _user_words(content, kind, meta)), None)

    def peers(self) -> list[CompanionPeer]:
        with self._connect() as conn:
            cols = _session_columns(conn)
            folder = "COALESCE(git_repo_root, cwd)" if {"cwd", "git_repo_root"} <= cols else "NULL"
            cwd = "cwd" if "cwd" in cols else "NULL"
            parent = "parent_session_id" if "parent_session_id" in cols else "NULL"
            rows = conn.execute(
                f"SELECT id, title, {folder}, {cwd}, source, {parent}, archived FROM sessions "
                "WHERE hidden = 0").fetchall()
        return [CompanionPeer(sid, title or "", root, cwd, source, parent, bool(archived))
                for sid, title, root, cwd, source, parent, archived in rows]
