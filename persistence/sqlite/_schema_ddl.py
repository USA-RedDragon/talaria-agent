"""The state.db DDL text, the SQL fragments it is built from, and the FTS layout checks that compare a database's stored tables with it."""

import logging
import re
import sqlite3
from typing import Sequence

from persistence.sqlite._state.keys import CRON_PRINCIPAL_ID, CRON_REQUEST_PREFIX

# Pre-split logger identity so log filtering/capture is unchanged.
logger = logging.getLogger("hermes_state")


def _sql_literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


# ``display_metadata = <this>`` merges a JSON object parameter into the column (its keys win, a null value
# removes a key): a row-addressed rewrite must not wipe a key another writer added meanwhile (a reaction).
_MERGE_DISPLAY_META = "json_patch(CASE WHEN json_valid(display_metadata) THEN display_metadata ELSE '{}' END, COALESCE(?, '{}'))"


def _sql_json_extract(expression: str, path: str) -> str:
    """Build a non-throwing JSON marker lookup for a JSON TEXT column."""

    safe_json = (
        f"(CASE WHEN json_valid({expression}) "
        f"THEN {expression} ELSE json_object() END)"
    )
    return f"json_extract({safe_json}, {_sql_literal(path)})"

# ── Session lineage predicates ({a} = sessions alias) ───────────────────────

# /branch child (kept visible, never cascade-deleted): stable marker OR legacy end_reason heuristic.
_BRANCH_CHILD_SQL = (f"{_sql_json_extract('{a}.model_config', '$._branched_from')} IS NOT NULL"
    " OR EXISTS (SELECT 1 FROM sessions p            WHERE p.id = {a}.parent_session_id"
    "            AND p.end_reason = 'branched'            AND {a}.started_at >= p.ended_at)")
_COMPRESSION_CHILD_SQL = ("EXISTS (SELECT 1 FROM sessions p        WHERE p.id = {a}.parent_session_id"
    "        AND p.end_reason = 'compression')")

# 'session_switch' creates no child row today, but pre-marker DBs hold legacy reset children whose parent
# ended that way.  Must stay identical to the recovery fence in find_latest_gateway_session_for_peer.
_RESET_END_REASONS = ("session_reset", "session_switch", "idle", "daily", "suspended", "resume_pending_expired")
_RESET_END_REASONS_SQL = ", ".join(f"'{reason}'" for reason in _RESET_END_REASONS)


def _legacy_reset_child_sql(alias: str, reasons_sql: str) -> str:
    """Pre-marker reset-continuation heuristic: child rides its parent's exact non-empty routing key and the
    parent ended at a reset boundary.  Shared by ``_RESET_CHILD_SQL`` and ``reopen_session()`` so the two
    cannot drift; ``reasons_sql`` is a literal or placeholder list."""
    return (f"EXISTS (SELECT 1 FROM sessions p            WHERE p.id = {alias}.parent_session_id"
        f"            AND p.end_reason IN ({reasons_sql})            AND {alias}.session_key IS NOT NULL"
        f"            AND {alias}.session_key != ''            AND {alias}.session_key = p.session_key)")


# A reset starts a separate user-visible conversation though rows keep parent_session_id for lineage.
# Stable marker, or the same-key fallback for pre-marker rows (exact key keeps subagent children out).
_RESET_CHILD_SQL = (f"{_sql_json_extract('{a}.model_config', '$._reset_from')} IS NOT NULL"
    " OR " + _legacy_reset_child_sql("{a}", _RESET_END_REASONS_SQL))


def compression_continuation_sql(alias: str) -> str:
    return " AND ".join(
        f"{_sql_json_extract(f'{alias}.model_config', '$.' + marker)} IS NULL"
        for marker in ("_branched_from", "_delegate_from", "_reset_from")
    ) + f" AND COALESCE({alias}.source, '') != 'tool'"


def _ephemeral_child_sql(alias: str = "s") -> str:
    """Subagent runs, not branch, reset, or compression children."""
    return (f"({alias}.parent_session_id IS NOT NULL AND NOT ({_BRANCH_CHILD_SQL.format(a=alias)})"
        f" AND NOT ({_COMPRESSION_CHILD_SQL.format(a=alias)}) AND NOT ({_RESET_CHILD_SQL.format(a=alias)}))")


# v32 (#140315): no data migration. #106742 added runtime_epoch, session_admissions, worker_executions,
# worker_receipts and three columns to SCHEMA_SQL under v31. Drift is detected by the schema read probe
# (schema_read_probe_statements), never by this number, and its catch-up is the declarative
# executescript(SCHEMA_SQL) + _reconcile_columns() every writable open already runs (additive,
# idempotent). The bump only records that the declared shape changed; a new table or column needs no bump.
# v33: data-only — re-tag delegate subagent rows that lost ``_delegate_from`` (see _run_data_migrations).
# v34: data-only — a finished subagent's record loses a late ``gateway_shutdown`` stamp and its session is closed.
SCHEMA_VERSION = 34

# FTS storage-layout version, tracked INDEPENDENTLY of SCHEMA_VERSION in the
# state_meta key ``fts_storage_version``. The main schema version advances
# freely on open (so future migrations always land); the FTS *layout* only
# reaches the current version when a DB is either born fresh or explicitly
# optimized via ``hermes sessions optimize-storage``. A legacy DB sits at
# layout 0 (marker absent) with a working inline index until the user opts in.
#   1 = v23 external-content layout with a tool-row-excluded trigram
#   2 = trigram also excludes structured tool_calls JSON
#   3 = messages_fts source aligned to a stable projection view
#       (``messages_fts_src``): always-truncate tool rows to the prefix, no
#       moving high-water boundary. The external-content source now reads
#       back EXACTLY what the triggers indexed, so the rank=1
#       'integrity-check' probe cannot drift from the stored index (the
#       recurring fts5 "checksum mismatch" / leaked-token failures).
FTS_STORAGE_VERSION = 3

# Tool results are often multi-megabyte machine payloads. The base FTS index
# stores only a bounded prefix of every tool row; tool rows are skipped by
# default in search, and explicit tool-only search uses a LIKE fallback over
# the full stored content, so no search capability is lost. The projection
# below is STABLE — it depends only on the row being written, never on
# mutable ``state_meta`` markers — which is what keeps the external-content
# integrity checker and the trigger 'delete'/'update' commands in agreement
# with the stored index forever.
FTS_TOOL_CONTENT_PREFIX_CHARS = 8_192


def _fts_indexed_content_sql(alias: str) -> str:
    return f"""CASE WHEN {alias}.role = 'tool'
         THEN substr(COALESCE({alias}.content, ''), 1, {FTS_TOOL_CONTENT_PREFIX_CHARS})
         ELSE {alias}.content END"""


_FTS_NEW_INDEXED_CONTENT_SQL = _fts_indexed_content_sql("new")
_FTS_OLD_INDEXED_CONTENT_SQL = _fts_indexed_content_sql("old")


_FTS_TRIGGERS = ("messages_fts_insert", "messages_fts_delete", "messages_fts_update",
                 "messages_fts_trigram_insert", "messages_fts_trigram_delete", "messages_fts_trigram_update")

WATCHER_META_FILTER = "substr(key, 1, 5) COLLATE NOCASE IN ('goal:', 'loop:', 'heart')"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS system_prompts (
    hash TEXT PRIMARY KEY,
    prompt TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    runtime_revision INTEGER NOT NULL DEFAULT 0,
    runtime_generation INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL,
    created_source TEXT,
    user_id TEXT,
    session_key TEXT,
    chat_id TEXT,
    chat_type TEXT,
    thread_id TEXT,
    display_name TEXT,
    origin_json TEXT,
    expiry_finalized INTEGER DEFAULT 0,
    model TEXT,
    model_config TEXT,
    system_prompt TEXT,
    system_prompt_hash TEXT,
    parent_session_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    end_reason TEXT,
    message_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    reasoning_tokens INTEGER DEFAULT 0,
    cwd TEXT,
    git_branch TEXT,
    git_repo_root TEXT,
    git_metadata_generation INTEGER NOT NULL DEFAULT 0,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    title TEXT,
    title_source TEXT,
    last_activity_at REAL,
    last_activity_description TEXT,
    last_activity_provenance TEXT,
    api_call_count INTEGER DEFAULT 0,
    handoff_state TEXT,
    handoff_platform TEXT,
    handoff_error TEXT,
    compression_failure_cooldown_until REAL,
    compression_failure_error TEXT,
    compression_fallback_streak INTEGER NOT NULL DEFAULT 0,
    compression_ineffective_count INTEGER NOT NULL DEFAULT 0,
    compression_recovery_deadline REAL,
    compression_overload_streak INTEGER NOT NULL DEFAULT 0,
    profile_name TEXT,
    transport_profile TEXT,
    rewind_count INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    auto_archived INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    hidden INTEGER NOT NULL DEFAULT 0,
    last_read_at REAL,
    tool_names TEXT,
    transcript_revision INTEGER NOT NULL DEFAULT 0,
    prompt_cache_clock TEXT,
    FOREIGN KEY (parent_session_id) REFERENCES sessions(id),
    FOREIGN KEY (system_prompt_hash) REFERENCES system_prompts(hash)
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT,
    tool_call_id TEXT,
    tool_calls TEXT,
    tool_name TEXT,
    effect_disposition TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER,
    finish_reason TEXT,
    reasoning TEXT,
    reasoning_content TEXT,
    reasoning_details TEXT,
    codex_reasoning_items TEXT,
    codex_message_items TEXT,
    platform_message_id TEXT,
    observed INTEGER DEFAULT 0,
    _compressed_summary INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    compacted INTEGER NOT NULL DEFAULT 0,
    api_content TEXT,
    display_kind TEXT,
    display_metadata TEXT,
    display_identity BLOB,
    display_order INTEGER,
    message_uid TEXT,
    absorbed_message_uids TEXT,
    tool_call_uids TEXT,
    tool_call_uid TEXT
);

CREATE TABLE IF NOT EXISTS session_model_usage (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    billing_provider TEXT NOT NULL DEFAULT '',
    billing_base_url TEXT NOT NULL DEFAULT '',
    billing_mode TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '',
    api_call_count INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0,
    actual_cost_usd REAL NOT NULL DEFAULT 0,
    cost_status TEXT,
    cost_source TEXT,
    first_seen REAL,
    last_seen REAL,
    PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode, task)
);

CREATE TABLE IF NOT EXISTS runtime_epoch (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    epoch INTEGER NOT NULL CHECK (epoch > 0),
    instance_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_admissions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id TEXT NOT NULL UNIQUE,
    request_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    target_session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    lineage_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    intent TEXT NOT NULL CHECK (intent IN ('queue','steer','redirect')),
    status TEXT NOT NULL CHECK (status IN ('queued','started','unknown','terminal')),
    outcome TEXT,
    owner_epoch INTEGER,
    generation INTEGER,
    UNIQUE (principal_id, target_session_id, request_id),
    CHECK (status != 'started' OR (owner_epoch IS NOT NULL AND generation IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS session_admissions_pending
    ON session_admissions(target_session_id, status, seq);
-- Cron run history finds a job's unified-runtime runs by the scheduler principal's request ids
-- (``cron:<job>:<execution>``); without this a lookup walked
-- every cron admission of every job. Partial: interactive turns, the bulk of admissions, pay
-- nothing for it. The constant leading column gives the planner equality + range over a covering
-- index, so it beats the UNIQUE autoindex's bare principal_id prefix even without ANALYZE stats.
-- The WHERE is built from CRON_PRINCIPAL_ID, the literal the run queries inline, so they cannot drift.
CREATE INDEX IF NOT EXISTS idx_session_admissions_cron_request
    ON session_admissions(principal_id, request_id, target_session_id) WHERE principal_id = '""" + CRON_PRINCIPAL_ID + """';
CREATE TABLE IF NOT EXISTS worker_executions (
    execution_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL CHECK (kind IN ('cron','child','compute','kanban')),
    owner_epoch INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('registered','running','unknown','terminal')),
    adoption_digest TEXT NOT NULL,
    last_sequence INTEGER NOT NULL DEFAULT 0 CHECK (last_sequence >= 0)
);
-- Lineage-wide worker exclusion (claim/register/reset) probes every row of a conversation's lineage
-- inside the write transaction; without this each probe scanned the whole (only-growing) table.
CREATE INDEX IF NOT EXISTS idx_worker_executions_session_status
    ON worker_executions(session_id, status);
CREATE TABLE IF NOT EXISTS worker_receipts (
    execution_id TEXT NOT NULL REFERENCES worker_executions(execution_id) ON DELETE RESTRICT,
    sequence INTEGER NOT NULL CHECK (sequence > 0),
    payload_digest TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (execution_id, sequence)
);

CREATE TABLE IF NOT EXISTS state_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_state_meta_watchers ON state_meta(key COLLATE NOCASE)
    WHERE """ + WATCHER_META_FILTER + """;

CREATE TABLE IF NOT EXISTS gateway_routing (
    scope TEXT NOT NULL DEFAULT '',
    session_key TEXT NOT NULL,
    entry_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (scope, session_key)
);

CREATE TABLE IF NOT EXISTS gateway_hygiene_state (
    session_key TEXT PRIMARY KEY,
    failure_streak INTEGER NOT NULL DEFAULT 0
);

-- Monotonic conversation generation per routing peer (#96811).
--
-- A host-declared conversation key (X-Hermes-Session-Key / build_session_key)
-- is per-CHAT and outlives any single conversation on it, so the prompt-cache
-- affinity scope derived from it must be qualified by which conversation is
-- currently live. Deriving that from the session rows themselves
-- (COUNT/MAX over _RESET_END_REASONS boundaries) cannot prove non-reuse:
-- delete_session() and bulk pruning remove ended rows, so an aggregate can
-- return a pair it already emitted and hand a new conversation a retired
-- affinity identity.
--
-- This counter lives outside prunable session history and only ever
-- increments, once per boundary actually written, so a generation can never
-- be reused for a peer even if every session row behind it is deleted.
--
-- These rows are deliberately NEVER garbage-collected, including when every
-- session row for the peer is gone. Collecting one resets that peer to "no
-- generation", so its next boundary writes generation = 1 again and re-issues
-- a gwk_ scope a retired conversation already used — exactly the ABA this
-- table exists to close. Do not add it to delete_session()'s cascade or to any
-- prune sweep. One (TEXT, TEXT, INTEGER) row per routing peer is the intended,
-- bounded cost.
CREATE TABLE IF NOT EXISTS conversation_generations (
    source TEXT NOT NULL,
    session_key TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source, session_key)
);

-- Per-backend liveness heartbeat (#94895). Each serve / tui_gateway process
-- registers a row at startup and refreshes ``last_heartbeat`` periodically.
-- The startup orphan sweep (sessions.startup_orphan_reap) consults this
-- table to avoid reaping rows whose owning backend is still alive but
-- just idle (multi-backend state.db shared by isolated serve processes).
-- A backend whose ``last_heartbeat`` is older than the heartbeat staleness
-- window is treated as dead; rows without ANY matching heartbeat fall back
-- to the original staleness predicate so legacy deployments keep working.
CREATE TABLE IF NOT EXISTS gateway_heartbeats (
    backend_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    started_at REAL NOT NULL,
    last_heartbeat REAL NOT NULL,
    profile TEXT NOT NULL DEFAULT '',
    host TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS compression_locks (
    session_id TEXT PRIMARY KEY,
    holder TEXT NOT NULL,
    acquired_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS session_turn_leases (
    conversation_id TEXT PRIMARY KEY,
    holder TEXT NOT NULL,
    acquired_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS async_delegations (
    delegation_id TEXT PRIMARY KEY,
    origin_session TEXT NOT NULL,
    origin_ui_session_id TEXT NOT NULL DEFAULT '',
    parent_session_id TEXT,
    state TEXT NOT NULL,
    dispatched_at REAL NOT NULL,
    completed_at REAL,
    updated_at REAL NOT NULL,
    event_json TEXT,
    result_json TEXT,
    delivery_state TEXT NOT NULL DEFAULT 'pending',
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    delivered_at REAL,
    owner_pid INTEGER,
    owner_started_at INTEGER,
    task_json TEXT,
    -- Owner-side execution fence (unified runtime).
    owner_execution_id TEXT,
    delivery_claim TEXT,
    delivery_claimed_at REAL,
    -- Mirrors the delegation tool's own CREATE TABLE (tools/async_delegation.py
    -- _initialize_schema). Keeping the canonical fresh-install shape identical
    -- to the tool's avoids a silent schema drift: the tool's lazy
    -- ALTER TABLE ADD COLUMN used to be the only source of this column, so two
    -- databases at the same schema_version had different
    -- async_delegations shapes depending on whether the delegation tool had
    -- ever run, breaking rebuild/replay pipelines that reconstruct state.db
    -- from the canonical schema (#94691).
    origin_session_id TEXT NOT NULL DEFAULT ''
);

-- A completion snapshot outlives replacement or pruning of its async_delegations row.
CREATE TABLE IF NOT EXISTS delegation_result_inbox (
    inbox_order INTEGER PRIMARY KEY,
    receipt_id TEXT NOT NULL UNIQUE DEFAULT (lower(hex(randomblob(16)))),
    parent_session_id TEXT NOT NULL,
    delegation_id TEXT NOT NULL,
    state TEXT NOT NULL,
    completed_at REAL NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_delegation_result_inbox_parent_order
    ON delegation_result_inbox(parent_session_id, completed_at, delegation_id, inbox_order);

-- Durable subagent records (persistence.authority.subagents): what delegate_task(action='continue') rebuilds a
-- child from after a restart or crash, and the worktree pin the startup sweep honours (``pinned``).
CREATE TABLE IF NOT EXISTS resumable_subagents (
    subagent_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    stop_cause TEXT,
    owner_pid INTEGER,
    owner_started_at INTEGER,
    record_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL
);

CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source);
CREATE INDEX IF NOT EXISTS idx_sessions_source_id ON sessions(source, id);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_tool_time ON messages(timestamp, id) WHERE role = 'tool';
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
-- Partial index for the Insights assistant tool-call scan
-- (agent/insights.py _get_tool_usage / _get_skill_usage): those queries filter
-- messages by role='assistant' AND tool_calls IS NOT NULL, a small fraction of
-- rows on a large state.db. role and tool_calls are base columns, so this can
-- live in SCHEMA_SQL rather than DEFERRED_INDEX_SQL.
CREATE INDEX IF NOT EXISTS idx_messages_assistant_calls_by_session
    ON messages(session_id)
    WHERE role = 'assistant' AND tool_calls IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_compression_locks_expires ON compression_locks(expires_at);
CREATE INDEX IF NOT EXISTS idx_session_turn_leases_expires ON session_turn_leases(expires_at);
CREATE INDEX IF NOT EXISTS idx_session_model_usage_session ON session_model_usage(session_id);
CREATE INDEX IF NOT EXISTS idx_session_model_usage_model ON session_model_usage(model);
CREATE INDEX IF NOT EXISTS idx_async_delegations_delivery
    ON async_delegations(delivery_state, completed_at);
"""

# One predicate for the upgrade backfill and the triggers. At completion time
# 'delivered' means every child waits on a promised auto-resume, not a result.
_DELEGATION_RESULT_IN_FLIGHT_SQL = "('running','handed_off','stalling')"
DELEGATION_RESULT_ELIGIBLE_SQL = f"""
    new.state NOT IN {_DELEGATION_RESULT_IN_FLIGHT_SQL} AND new.delivery_state = 'pending'
    AND new.parent_session_id <> '' AND new.completed_at IS NOT NULL
"""
DELEGATION_RESULT_INSERT_SQL = """
    INSERT INTO delegation_result_inbox (parent_session_id, delegation_id, state, completed_at, result_json)
    SELECT new.parent_session_id, new.delegation_id, new.state, new.completed_at, COALESCE(new.result_json, '{}')
"""
# Installed atomically with the first backfill, after reconciling legacy columns.
# The triggers also cover old writer processes during a rolling upgrade and the
# receipted worker completion on the authority connection.
DELEGATION_RESULT_TRIGGER_NAMES = ("async_delegations_result_inbox_update", "async_delegations_result_inbox_insert")
DELEGATION_RESULT_TRIGGERS_SQL = f"""
CREATE TRIGGER IF NOT EXISTS {DELEGATION_RESULT_TRIGGER_NAMES[0]}
AFTER UPDATE OF state ON async_delegations
WHEN old.state IN {_DELEGATION_RESULT_IN_FLIGHT_SQL} AND {DELEGATION_RESULT_ELIGIBLE_SQL}
BEGIN
    {DELEGATION_RESULT_INSERT_SQL};
END;
CREATE TRIGGER IF NOT EXISTS {DELEGATION_RESULT_TRIGGER_NAMES[1]}
AFTER INSERT ON async_delegations
WHEN {DELEGATION_RESULT_ELIGIBLE_SQL}
BEGIN
    {DELEGATION_RESULT_INSERT_SQL};
END;
"""

# The message ids whose content changed in place or that were inserted at or below the highest id ever
# assigned, the newest MESSAGES_CONTENT_CHANGE_ROWS kept: a reader's derived content index catches up from
# it and rebuilds when the rows it needs were trimmed. The triggers fire for every writer of the file.
MESSAGES_CONTENT_CHANGE_ROWS = 4096
MESSAGES_CONTENT_CHANGE_TRIGGERS = ("messages_media_content_update", "messages_media_content_insert")
MESSAGES_CONTENT_CHANGES_SQL = f"""
CREATE TABLE IF NOT EXISTS messages_content_changes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL
);
DROP TRIGGER IF EXISTS {MESSAGES_CONTENT_CHANGE_TRIGGERS[0]};
CREATE TRIGGER IF NOT EXISTS {MESSAGES_CONTENT_CHANGE_TRIGGERS[0]}
AFTER UPDATE OF id, content ON messages
WHEN new.content IS NOT old.content OR new.id IS NOT old.id
BEGIN
    INSERT INTO messages_content_changes (message_id) VALUES (new.id);
    DELETE FROM messages_content_changes
    WHERE seq <= (SELECT max(seq) FROM messages_content_changes) - {MESSAGES_CONTENT_CHANGE_ROWS};
END;
DROP TRIGGER IF EXISTS {MESSAGES_CONTENT_CHANGE_TRIGGERS[1]};
CREATE TRIGGER IF NOT EXISTS {MESSAGES_CONTENT_CHANGE_TRIGGERS[1]}
AFTER INSERT ON messages
WHEN new.id <= COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'messages'), 0)
BEGIN
    INSERT INTO messages_content_changes (message_id) VALUES (new.id);
    DELETE FROM messages_content_changes
    WHERE seq <= (SELECT max(seq) FROM messages_content_changes) - {MESSAGES_CONTENT_CHANGE_ROWS};
END;
"""

# Optional access paths, never required by INDEXED BY. Each missing index scans
# all messages under SQLite's only writer: build on an empty store or during
# exclusive maintenance, not when a rolling successor opens a populated store.
TRANSCRIPT_INDEXES = {
    "idx_messages_removed": "messages(session_id) WHERE active = 0 AND compacted = 0",
    "idx_messages_live": "messages(session_id, id) WHERE active = 1",
    "idx_messages_uid_copies": "messages(message_uid, session_id)",
}
TRANSCRIPT_INDEX_SQL = tuple(
    f"CREATE INDEX IF NOT EXISTS {name} ON {definition}" for name, definition in TRANSCRIPT_INDEXES.items()
)

# Indexes on later-added columns must run AFTER _reconcile_columns(), or executescript fails on legacy DBs.
# sessions_runtime_ledger_delete_guard: every delete path in this release retires a session's ledger rows
# (session_admissions / worker_executions, ON DELETE RESTRICT) first, so only a release that predates the
# gateway runtime reaches it. Such a release (schema_version 31 too, and it never refuses a newer schema)
# otherwise dies on the bare FK with no hint. It prints the RAISE text verbatim and buckets errors by phrase,
# so the text must stay free of the words it reads as storage damage, lock contention or disk trouble.
DEFERRED_INDEX_SQL = """
DROP TRIGGER IF EXISTS sessions_runtime_ledger_delete_guard;
CREATE TRIGGER IF NOT EXISTS sessions_runtime_ledger_delete_guard
BEFORE DELETE ON sessions
WHEN EXISTS (SELECT 1 FROM session_admissions WHERE target_session_id = old.id)
  OR EXISTS (SELECT 1 FROM worker_executions WHERE session_id = old.id)
BEGIN
    SELECT RAISE(ABORT, 'Refused to delete a session that has gateway runtime history: state.db was upgraded by a newer Hermes, and this older Hermes cannot delete such sessions. Downgrading is unsupported. Run hermes update to go back to the newer release, or restore the pre-update snapshot: https://hermes-agent.nousresearch.com/docs/getting-started/updating#rolling-back-to-an-older-release');
END;
DROP TRIGGER IF EXISTS messages_transcript_revision_update;
CREATE TRIGGER IF NOT EXISTS messages_transcript_revision_update
AFTER UPDATE OF role, content, api_content, tool_calls, tool_call_id, tool_name, reasoning, reasoning_content,
    reasoning_details ON messages
BEGIN
    -- An in-place rewrite (prompt expansion, multimodal context, a redaction) moves neither the
    -- active row count nor the highest id; this write-side revision is what a transcript-derived
    -- cache keys on (conversation_revision). Whoever wrote the row, old builds included.
    UPDATE sessions SET transcript_revision = transcript_revision + 1 WHERE id = new.session_id;
END;
DROP TRIGGER IF EXISTS messages_display_revision_update;
CREATE TRIGGER IF NOT EXISTS messages_display_revision_update
AFTER UPDATE OF codex_reasoning_items, codex_message_items, display_kind, display_metadata ON messages
BEGIN
    -- A reaction, a display rewrite or checkpoint pruning: a transcript poller's cursor
    -- (transcript_cursor_state) keys on these too. Its own name, so an older build's open, which
    -- recreates the trigger above with that build's column list, leaves this one in place.
    UPDATE sessions SET transcript_revision = transcript_revision + 1 WHERE id = new.session_id;
END;
CREATE INDEX IF NOT EXISTS idx_messages_session_active
    ON messages(session_id, active, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_display_page
    ON messages(session_id, display_order, active DESC, id DESC)
    WHERE active = 1 OR compacted = 1;
CREATE INDEX IF NOT EXISTS idx_messages_display_backfill
    ON messages(session_id) WHERE (display_order IS NULL OR display_identity IS NULL)
    AND (active = 1 OR compacted = 1);
CREATE INDEX IF NOT EXISTS idx_messages_display_identity
    ON messages(session_id, display_identity, display_order)
    WHERE display_identity IS NOT NULL AND (active = 1 OR compacted = 1);
DROP TRIGGER IF EXISTS messages_message_uid_insert;
CREATE TRIGGER IF NOT EXISTS messages_message_uid_insert
AFTER INSERT ON messages WHEN new.message_uid IS NULL
BEGIN
    -- Every row carries a message_uid, whoever wrote it: a build that predates the column binds NULL, so
    -- the store mints one on its behalf (the current build always binds a uid; this never fires for it).
    -- The note lives inside the body: a comment before DROP/CREATE would defeat the settled-trigger skip.
    UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE id = new.id;
END;
DROP TRIGGER IF EXISTS messages_display_order_insert;
CREATE TRIGGER IF NOT EXISTS messages_display_order_insert
AFTER INSERT ON messages WHEN new.display_order IS NULL
BEGIN
    UPDATE messages SET display_order = COALESCE((
        SELECT display_order FROM messages
        WHERE session_id = new.session_id AND id <> new.id
          AND (active = 1 OR compacted = 1)
          AND display_identity = new.display_identity AND display_order IS NOT NULL
        ORDER BY display_order LIMIT 1
    ), new.id) WHERE id = new.id;
END;
DROP TRIGGER IF EXISTS messages_display_visibility_update;
CREATE TRIGGER IF NOT EXISTS messages_display_visibility_update
AFTER UPDATE OF active, compacted ON messages
WHEN (new.active = 1 OR new.compacted = 1) <> (old.active = 1 OR old.compacted = 1)
BEGIN
    UPDATE messages SET display_order = MIN(new.id, COALESCE((
        SELECT display_order FROM messages
        WHERE session_id = new.session_id AND id <> new.id
          AND (active = 1 OR compacted = 1)
          AND display_identity = new.display_identity AND display_order IS NOT NULL
        ORDER BY display_order LIMIT 1
    ), new.id)) WHERE id = new.id
      AND (new.active = 1 OR new.compacted = 1);
    UPDATE messages SET display_order = (SELECT display_order FROM messages WHERE id = new.id)
    WHERE session_id = new.session_id AND id <> new.id AND (active = 1 OR compacted = 1)
      AND display_identity = new.display_identity
      AND (new.active = 1 OR new.compacted = 1);
    UPDATE messages SET display_order = (
        SELECT MIN(peer.id) FROM messages AS peer
        WHERE peer.session_id = old.session_id AND (peer.active = 1 OR peer.compacted = 1)
          AND peer.display_identity = old.display_identity
    ) WHERE session_id = old.session_id AND (active = 1 OR compacted = 1)
      AND display_identity = old.display_identity
      AND NOT (new.active = 1 OR new.compacted = 1);
END;
DROP TRIGGER IF EXISTS messages_display_identity_update;
CREATE TRIGGER IF NOT EXISTS messages_display_identity_update
AFTER UPDATE OF role, content, timestamp, tool_call_id, tool_calls, tool_name,
                display_kind ON messages
WHEN new.role IS NOT old.role
  OR new.content IS NOT old.content
  OR new.timestamp IS NOT old.timestamp
  OR new.tool_call_id IS NOT old.tool_call_id
  OR new.tool_calls IS NOT old.tool_calls
  OR new.tool_name IS NOT old.tool_name
  OR new.display_kind IS NOT old.display_kind
BEGIN
    UPDATE messages SET display_identity = NULL, display_order = NULL
    WHERE id = new.id OR (
        session_id = old.session_id AND display_identity = old.display_identity
        AND (active = 1 OR compacted = 1)
    );
END;
DROP TRIGGER IF EXISTS messages_display_identity_delete;
CREATE TRIGGER IF NOT EXISTS messages_display_identity_delete
AFTER DELETE ON messages WHEN old.active = 1 OR old.compacted = 1
BEGIN
    UPDATE messages SET display_order = (
        SELECT MIN(peer.id) FROM messages AS peer
        WHERE peer.session_id = old.session_id AND (peer.active = 1 OR peer.compacted = 1)
          AND peer.display_identity = old.display_identity
    ) WHERE session_id = old.session_id AND (active = 1 OR compacted = 1)
      AND display_identity = old.display_identity;
END;
CREATE INDEX IF NOT EXISTS idx_messages_active_null
    ON messages(active) WHERE active IS NULL;
-- Logical-identity recovery (agent.transcript_repair._active_logical_message_row) runs inside the write lock.
CREATE INDEX IF NOT EXISTS idx_messages_session_uid
    ON messages(session_id, message_uid) WHERE active = 1;
CREATE INDEX IF NOT EXISTS idx_sessions_session_key
    ON sessions(session_key, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_gateway_peer
    ON sessions(source, user_id, chat_id, chat_type, thread_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_handoff_state
    ON sessions(handoff_state, started_at);
CREATE INDEX IF NOT EXISTS idx_sessions_system_prompt_hash
    ON sessions(system_prompt_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_tool_names
    ON sessions(tool_names);
-- Recent-session browsing must never derive recency by scanning messages.
-- This expression is the durable, indexable approximation used to preselect
-- a small candidate set before compression-chain and preview hydration.
CREATE INDEX IF NOT EXISTS idx_sessions_effective_activity
    ON sessions(COALESCE(last_activity_at, started_at) DESC, started_at DESC);
-- CLI/TUI listings match gateway rows stored as source='local' by created_source,
-- before LIMIT. created_source is reconciled onto legacy DBs, so this index lives
-- here rather than in SCHEMA_SQL. A source-only index would walk every local row
-- (Desktop and TUI included) to find one surface.
CREATE INDEX IF NOT EXISTS idx_sessions_local_created_started
    ON sessions(created_source, started_at DESC)
    WHERE source = 'local';
-- The session listing hides delegate (sub-agent) runs by their model_config marker, which made every page
-- decode the JSON of every row (a busy owner has ~2x as many delegate rows as chats, scanned in each of the
-- listing's passes). This partial index holds only the rows the listing admits; its WHERE is the listing's
-- own predicate (persistence/sqlite/conversation/_store/sql_common._sql_json_extract), so the planner uses it.
CREATE INDEX IF NOT EXISTS idx_sessions_listable
    ON sessions(started_at DESC)
    WHERE json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._delegate_from') IS NULL;
-- The subagents a chat owns are found by walking down from it: a child names its delegator in the model_config
-- marker, so that lookup needs its own index (without it each level of the walk scanned every row).
-- Partial on the marker being set, so the session listing (which wants the rows WITHOUT one, idx_sessions_listable)
-- never picks it.
CREATE INDEX IF NOT EXISTS idx_sessions_delegate_from
    ON sessions(json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._delegate_from'))
    WHERE json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._delegate_from') IS NOT NULL;
-- A page of a chat's finished subagents is ordered and cut by (ended_at, id), newest first.
CREATE INDEX IF NOT EXISTS idx_sessions_subagent_finished
    ON sessions(COALESCE(ended_at, started_at) DESC, id DESC)
    WHERE source = 'subagent';
-- One counter per session, bumped by every write that can change what a session list shows from its messages
-- (its first prompt, its last reply) and that does not already move sessions.transcript_revision (the triggers
-- above cover role, content, display_kind and display_metadata): an insert, a delete, or an update of the other
-- columns those reads use. The stored listing reuses each segment's preview and last reply while the pair holds
-- (persistence/sqlite/conversation/_store/stored_reads.picker_session_facts). Absent: nothing written since.
CREATE TABLE IF NOT EXISTS session_listing_revisions (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS compaction_display_prefix_v1 (
    session_id TEXT PRIMARY KEY,
    through_id INTEGER NOT NULL,
    schema_cookie INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS messages_prefix_insert BEFORE INSERT ON messages
WHEN new.id > 0
BEGIN
    DELETE FROM compaction_display_prefix_v1
    WHERE session_id IN (new.session_id, (SELECT session_id FROM messages WHERE id = new.id))
      AND through_id >= new.id;
END;
CREATE TRIGGER IF NOT EXISTS messages_prefix_move BEFORE UPDATE ON messages
WHEN old.id IS NOT new.id OR old.session_id IS NOT new.session_id
BEGIN
    DELETE FROM compaction_display_prefix_v1
    WHERE session_id IN (new.session_id, (SELECT session_id FROM messages WHERE id = new.id))
      AND through_id >= new.id;
END;
CREATE TRIGGER IF NOT EXISTS messages_prefix_update BEFORE UPDATE ON messages
BEGIN
    DELETE FROM compaction_display_prefix_v1 WHERE session_id = old.session_id AND through_id >= old.id;
END;
CREATE TRIGGER IF NOT EXISTS messages_prefix_delete BEFORE DELETE ON messages
BEGIN
    DELETE FROM compaction_display_prefix_v1 WHERE session_id = old.session_id AND through_id >= old.id;
END;
CREATE TRIGGER IF NOT EXISTS messages_listing_revision_insert AFTER INSERT ON messages
BEGIN
    INSERT INTO session_listing_revisions(session_id, revision) VALUES (new.session_id, 1)
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
CREATE TRIGGER IF NOT EXISTS messages_listing_revision_delete AFTER DELETE ON messages
BEGIN
    INSERT INTO session_listing_revisions(session_id, revision) VALUES (old.session_id, 1)
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
CREATE TRIGGER IF NOT EXISTS messages_listing_revision_update
AFTER UPDATE OF session_id, active, compacted, _compressed_summary, timestamp ON messages
BEGIN
    INSERT INTO session_listing_revisions(session_id, revision) VALUES (old.session_id, 1)
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
    INSERT INTO session_listing_revisions(session_id, revision) SELECT new.session_id, 1
    WHERE new.session_id IS NOT old.session_id
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
CREATE TRIGGER IF NOT EXISTS messages_listing_revision_replace_insert BEFORE INSERT ON messages
BEGIN
    INSERT INTO session_listing_revisions(session_id, revision)
    SELECT session_id, 1 FROM messages WHERE id = new.id AND session_id IS NOT new.session_id
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
CREATE TRIGGER IF NOT EXISTS messages_listing_revision_replace_update BEFORE UPDATE OF id ON messages
WHEN old.id IS NOT new.id
BEGIN
    INSERT INTO session_listing_revisions(session_id, revision)
    SELECT session_id, 1 FROM messages WHERE id = new.id AND session_id IS NOT new.session_id
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
DROP TRIGGER IF EXISTS messages_resume_revision_update;
CREATE TRIGGER IF NOT EXISTS messages_resume_revision_update
AFTER UPDATE OF id, effect_disposition, token_count, finish_reason, platform_message_id, observed,
    display_identity, message_uid, absorbed_message_uids, tool_call_uids, tool_call_uid ON messages
BEGIN
    -- Also evict prepared history: a fresh pending read alone cannot repair a stale projection.
    UPDATE sessions SET transcript_revision = transcript_revision + 1 WHERE id = new.session_id;
END;
CREATE TRIGGER IF NOT EXISTS messages_resume_order_update
AFTER UPDATE OF display_order ON messages
WHEN old.display_order IS NOT NULL AND new.display_order IS NOT old.display_order
BEGIN
    -- The insert trigger initializes a NULL order for every append; it is already fenced by
    -- the insert revision and must not turn an incremental tail read into a full re-read.
    UPDATE sessions SET transcript_revision = transcript_revision + 1 WHERE id = new.session_id;
END;
-- Bumped by every write of a local receipt, legacy binding or trash mark (any process, any build that has
-- these triggers): the stored session listing reuses what it read of those keys while it holds still, since
-- running chats commit every second and these keys change only when a chat is created, reset, moved or
-- trashed (persistence/sqlite/authority/_local.listing_meta_version).
CREATE TRIGGER IF NOT EXISTS state_meta_listing_version_insert AFTER INSERT ON state_meta
WHEN new.key GLOB 'gateway.local_policy.v1:*' OR new.key GLOB 'gateway.local_legacy.v1:*'
  OR new.key GLOB 'gateway.trash.v1.*'
BEGIN
    INSERT INTO state_meta(key, value) VALUES ('gateway.listing_meta_version.v1', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
CREATE TRIGGER IF NOT EXISTS state_meta_listing_version_update AFTER UPDATE ON state_meta
WHEN old.key GLOB 'gateway.local_policy.v1:*' OR old.key GLOB 'gateway.local_legacy.v1:*'
  OR old.key GLOB 'gateway.trash.v1.*' OR new.key GLOB 'gateway.local_policy.v1:*'
  OR new.key GLOB 'gateway.local_legacy.v1:*' OR new.key GLOB 'gateway.trash.v1.*'
BEGIN
    INSERT INTO state_meta(key, value) VALUES ('gateway.listing_meta_version.v1', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
CREATE TRIGGER IF NOT EXISTS state_meta_listing_version_delete AFTER DELETE ON state_meta
WHEN old.key GLOB 'gateway.local_policy.v1:*' OR old.key GLOB 'gateway.local_legacy.v1:*'
  OR old.key GLOB 'gateway.trash.v1.*'
BEGIN
    INSERT INTO state_meta(key, value) VALUES ('gateway.listing_meta_version.v1', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
END;
"""

#: The ``state_meta`` key counting writes to what ``session_projection_digest`` covers. The triggers below bump it
#: for every inserted or deleted session row and every update that moves a ``SESSION_PROJECTION_FIELDS`` column, in
#: any process and any build that has them, so the change watcher reads one row instead of hashing every session.
SESSION_PROJECTION_REVISION_KEY = "sessions.projection_revision.v1"
SESSION_PROJECTION_REVISION_TRIGGERS = (
    "sessions_projection_revision_insert", "sessions_projection_revision_update", "sessions_projection_revision_delete")


def _session_row_revision_sql() -> tuple[str, frozenset[str]]:
    required = {'session_row_revisions'}
    sql = """CREATE TABLE IF NOT EXISTS session_row_revisions (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    compact_revision INTEGER NOT NULL
) WITHOUT ROWID;
"""

    def bump(name, operation, rows, *, compact):
        required.add(f'session_row_revision_{name}')
        return f"""CREATE TRIGGER IF NOT EXISTS session_row_revision_{name} {operation}
BEGIN
    INSERT INTO session_row_revisions(session_id, revision, compact_revision)
    SELECT id, 1, {int(compact)} FROM ({rows}) WHERE id IS NOT NULL
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1,
        compact_revision = compact_revision + excluded.compact_revision;
END;
"""

    for op in ('INSERT', 'UPDATE'):
        sql += bump(op.lower(), f'AFTER {op} ON sessions', 'SELECT new.id AS id', compact=True)
    for name, op, hashes in (
        ('insert', 'AFTER INSERT', ('new.hash',)),
        ('update', 'AFTER UPDATE', ('old.hash', 'new.hash')),
        ('delete', 'AFTER DELETE', ('old.hash',)),
        ('replace_insert', 'BEFORE INSERT', ('(SELECT hash FROM system_prompts WHERE rowid = new.rowid)',)),
        ('replace_update', 'BEFORE UPDATE OF rowid, _rowid_, oid',
         ('(SELECT hash FROM system_prompts WHERE rowid = new.rowid)',)),
    ):
        keys = ', '.join(hashes)
        sql += bump(f'prompt_{name}', f'{op} ON system_prompts',
                    f'SELECT id FROM sessions WHERE system_prompt_hash IN ({keys}) OR tool_names IN ({keys})',
                    compact=False)
    return sql, frozenset(required)


_SESSION_ROW_SQL, SESSION_ROW_OBJECTS = _session_row_revision_sql()
DEFERRED_INDEX_SQL += _SESSION_ROW_SQL


LISTING_META_KEY_REVISION_TRIGGERS = tuple(f'state_meta_listing_key_revision_{op}' for op in ('insert', 'update', 'delete'))


def _listing_meta_key_revision_sql() -> str:
    def keys(alias):
        return ' OR '.join(f"{alias}.key GLOB '{prefix}'" for prefix in
                           ('gateway.local_policy.v1:*', 'gateway.local_legacy.v1:*', 'gateway.trash.v1.*'))

    def trigger(name, op, guard, rows):
        return f"""CREATE TRIGGER IF NOT EXISTS {name} AFTER {op} ON state_meta
WHEN {guard}
BEGIN
    INSERT INTO session_listing_meta_revisions(key, revision)
    SELECT key, 1 FROM ({rows}) WHERE key IS NOT NULL
    ON CONFLICT(key) DO UPDATE SET revision = revision + 1;
END;
"""

    insert, update, delete = LISTING_META_KEY_REVISION_TRIGGERS
    return ("CREATE TABLE IF NOT EXISTS session_listing_meta_revisions (key TEXT PRIMARY KEY, revision INTEGER NOT NULL) WITHOUT ROWID;\n"
            + trigger(insert, 'INSERT', keys('new'), 'SELECT new.key AS key')
            + trigger(update, 'UPDATE', f'{keys("old")} OR {keys("new")}',
                      f'SELECT old.key AS key WHERE {keys("old")} UNION SELECT new.key WHERE {keys("new")}')
            + trigger(delete, 'DELETE', keys('old'), 'SELECT old.key AS key'))


DEFERRED_INDEX_SQL += _listing_meta_key_revision_sql()


def _picker_revision_sql():
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

    triggers = []
    sql = """CREATE TABLE IF NOT EXISTS session_picker_revisions (
    session_scope INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    PRIMARY KEY (session_scope, session_id)
) WITHOUT ROWID;
CREATE UNIQUE INDEX IF NOT EXISTS idx_session_picker_revision ON session_picker_revisions(revision);
"""

    def add(name, event, table, guard=None, *, session='NULL'):
        name = f'picker_revision_{name}'
        triggers.append(name)
        when = f'\nWHEN {guard}' if guard else ''
        return f"""CREATE TRIGGER IF NOT EXISTS {name} {event} ON {table}{when}
BEGIN
    INSERT INTO session_picker_revisions(session_scope, session_id, revision)
    SELECT id IS NOT NULL, COALESCE(id, ''),
           COALESCE((SELECT MAX(revision) FROM session_picker_revisions), 0) + 1
    FROM (SELECT {session} AS id) WHERE true
    ON CONFLICT(session_scope, session_id) DO UPDATE SET revision = excluded.revision;
END;
"""

    def candidate(alias):
        return f"{_sql_json_extract(alias + '.model_config', '$._delegate_from')} IS NULL"

    def message_owner(alias):
        return f'EXISTS (SELECT 1 FROM sessions s WHERE s.id = {alias}.session_id AND {candidate("s")})'

    def conflicting_message(when):
        return (f'EXISTS (SELECT 1 FROM messages m JOIN sessions s ON s.id = m.session_id '
                f'WHERE m.id = new.id AND {when} AND {candidate("s")})')

    def meta_key(alias):
        return ' OR '.join(f"{alias}.key GLOB '{key}'" for key in (
            'gateway.local_policy.v1:*', 'gateway.local_legacy.v1:*', 'gateway.trash.v1.*', 'gateway.history_control.v1.*'))

    moved = ' OR '.join(f'old.{field} IS NOT new.{field}' for field in ('id', 'rowid', 'title', 'end_reason', 'ended_at', 'session_key'))
    session_fields = ('id', 'rowid', '_rowid_', 'oid', 'source', 'user_id', 'session_key', 'chat_id', 'origin_json',
                      'profile_name', 'title', 'model', 'ended_at', 'end_reason', 'git_branch', 'pinned', 'hidden',
                      'archived', 'cwd', 'git_repo_root', 'parent_session_id', 'model_config')
    message_fields = ('id', 'rowid', '_rowid_', 'oid', 'session_id', 'role', 'content', 'timestamp', 'active',
                      'compacted', '_compressed_summary', 'display_kind')
    sql += add('sessions_insert', 'AFTER INSERT', 'sessions')
    sql += add('sessions_delete', 'AFTER DELETE', 'sessions')
    sql += add('sessions_update', 'AFTER UPDATE OF ' + ', '.join(session_fields), 'sessions',
               f'{candidate("old")} OR {candidate("new")} OR {moved}')
    sql += add('sessions_activity', 'AFTER UPDATE OF started_at, last_activity_at, message_count', 'sessions',
               f'{candidate("old")} OR {candidate("new")}', session='new.id')
    replace_insert = conflicting_message('m.session_id IS NOT new.session_id')
    replace_update = conflicting_message('m.id IS NOT old.id AND m.session_id IS NOT new.session_id')
    def message_session(other):
        return f'CASE WHEN {other} THEN NULL ELSE new.session_id END'

    sql += add('messages_insert', 'BEFORE INSERT', 'messages', f'{message_owner("new")} OR {replace_insert}',
               session=message_session(replace_insert))
    sql += add('messages_delete', 'AFTER DELETE', 'messages', message_owner('old'), session='old.session_id')
    sql += add('messages_update', 'BEFORE UPDATE OF ' + ', '.join(message_fields), 'messages',
               f'{message_owner("old")} OR {message_owner("new")} OR {replace_update}',
               session=message_session(f'old.session_id IS NOT new.session_id OR {replace_update}'))

    def display_visible(alias):
        model_only = _sql_json_extract(f'{alias}.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)
        return f'(COALESCE({model_only}, 0) = 0)'

    sql += add('messages_visibility', 'AFTER UPDATE OF display_metadata', 'messages',
               f"new.role = 'assistant' AND {display_visible('old')} IS NOT {display_visible('new')} AND {message_owner('new')}",
               session='new.session_id')
    for event, guard in (('INSERT', meta_key('new')), ('UPDATE', f'{meta_key("old")} OR {meta_key("new")}'),
                         ('DELETE', meta_key('old'))):
        sql += add(f'meta_{event.lower()}', f'AFTER {event}', 'state_meta', guard)
    for event in ('INSERT', 'UPDATE', 'DELETE'):
        update = 'UPDATE OF seq, admission_id, principal_id, target_session_id, request_id, status'
        sql += add(f'admissions_{event.lower()}', f'AFTER {update if event == "UPDATE" else event}', 'session_admissions')
    return sql, tuple(triggers)


_PICKER_REVISION_SQL, PICKER_REVISION_TRIGGERS = _picker_revision_sql()
DEFERRED_INDEX_SQL += _PICKER_REVISION_SQL


def _session_projection_revision_sql() -> str:
    from persistence.housekeeping.maintenance import SESSION_PROJECTION_FIELDS

    key = _sql_literal(SESSION_PROJECTION_REVISION_KEY)
    bump = (f"    INSERT INTO state_meta(key, value) VALUES ({key}, '1')\n"
            "    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;\n")

    def stamp(row: str) -> str:
        return (f"    INSERT INTO session_projection_revisions(session_id, revision)\n"
                f"    SELECT {row}.id, CAST(value AS INTEGER) FROM state_meta WHERE key = {key}\n"
                "    ON CONFLICT(session_id) DO UPDATE SET revision = excluded.revision;\n")

    moved = "\n  OR ".join(f"new.{field} IS NOT old.{field}" for field in SESSION_PROJECTION_FIELDS)
    insert, update, delete = SESSION_PROJECTION_REVISION_TRIGGERS
    return ("CREATE TABLE IF NOT EXISTS session_projection_revisions (\n"
            "    session_id TEXT PRIMARY KEY,\n    revision INTEGER NOT NULL\n) WITHOUT ROWID;\n"
            "CREATE INDEX IF NOT EXISTS idx_session_projection_revisions_revision\n"
            "    ON session_projection_revisions(revision);\n"
            f"DROP TRIGGER IF EXISTS {insert};\n"
            f"CREATE TRIGGER IF NOT EXISTS {insert} AFTER INSERT ON sessions\nBEGIN\n{bump}{stamp('new')}END;\n"
            f"DROP TRIGGER IF EXISTS {update};\n"
            f"CREATE TRIGGER IF NOT EXISTS {update} AFTER UPDATE ON sessions\nWHEN {moved}\n"
            f"BEGIN\n{bump}{stamp('old')}{stamp('new')}END;\n"
            f"DROP TRIGGER IF EXISTS {delete};\n"
            f"CREATE TRIGGER IF NOT EXISTS {delete} AFTER DELETE ON sessions\nBEGIN\n{bump}{stamp('old')}END;\n")


def _finished_roster_revision_sql() -> str:
    from persistence.sqlite._state.trash import TRASH_PREFIX

    def marker(row, key):
        return _sql_json_extract(f"{row}.model_config", f"$._{key}")

    def safe_config(column):
        return f"CASE WHEN json_valid({column}) THEN {column} ELSE json_object() END"

    def last_text(row, key):
        return (f"(SELECT CASE WHEN type = 'text' THEN value END FROM json_each({safe_config(f'{row}.model_config')}) "
                f"WHERE key = '_{key}' ORDER BY id DESC LIMIT 1)")

    def legacy_config(column):
        return f"({column} IS NOT NULL AND NOT json_valid({column}))"

    def noncanonical_agent(column):
        duplicate = f"json_type(json_remove({safe_config(column)}, '$._subagent_id'), '$._subagent_id') IS NOT NULL"
        return f"({legacy_config(column)} OR {duplicate})"

    def changed(*expressions):
        return " OR ".join(f"{expr('old')} IS NOT {expr('new')}" for expr in expressions)

    def columns(*names):
        return " OR ".join(f"old.{name} IS NOT new.{name}" for name in names)

    def relevant(row):
        return f"{row}.source = 'subagent' OR {marker(row, 'delegate_from')} IS NOT NULL OR {row}.end_reason = 'compression'"

    def children(parent):
        return (f"SELECT id FROM sessions INDEXED BY idx_sessions_parent "
                f"WHERE parent_session_id = {parent} AND source = 'subagent'")

    def session_conflicts(exclude_old):
        remaining = " AND s.id IS NOT old.id" if exclude_old else ""
        same_id = f"SELECT s.id, s.source FROM sessions s WHERE s.id = new.id AND ({relevant('s')}){remaining}"
        same_title = (f"SELECT s.id, s.source FROM sessions s WHERE new.title IS NOT NULL AND s.title = new.title "
                      f"AND ({relevant('s')}){remaining}")
        same_rowid = f"SELECT s.id, s.source FROM sessions s WHERE s.rowid = new.rowid AND ({relevant('s')}){remaining}"
        conflicts = f"({same_id} UNION {same_title} UNION {same_rowid})"
        return (f"SELECT id FROM {conflicts}",
                f"SELECT c.id FROM {conflicts} s JOIN sessions c INDEXED BY idx_sessions_parent "
                "ON c.parent_session_id = s.id WHERE s.source = 'subagent' AND c.source = 'subagent'")

    def add(name, operation, table, when, *dirty, layout=False, counter='finished_roster_revisions'):
        if layout:
            add(f'layout_{name}', operation, table, when, *dirty, counter='finished_roster_layout')
        if table == 'resumable_subagents':
            triggers.append(f"DROP TRIGGER IF EXISTS finished_roster_{name};\n")
        seeds = " UNION ".join(dirty)
        triggers.append(f"""CREATE TRIGGER IF NOT EXISTS finished_roster_{name}
{operation} ON {table} WHEN {when}
BEGIN
    INSERT INTO {counter}(session_id, revision)
    SELECT id, 1 FROM (
        WITH RECURSIVE affected(id) AS (
            {seeds}
            UNION
            SELECT {delegate} FROM affected a JOIN sessions s ON s.id = a.id
            WHERE {delegate} IS NOT NULL
            UNION
            SELECT s.parent_session_id FROM affected a JOIN sessions s ON s.id = a.id
            LEFT JOIN sessions p ON p.id = s.parent_session_id
            WHERE s.parent_session_id IS NOT NULL
              AND ({delegate} IS NOT NULL OR (p.end_reason = 'compression' AND s.source = 'subagent'))
        ) SELECT id FROM affected
    ) WHERE id IS NOT NULL
    ON CONFLICT(session_id) DO UPDATE SET revision = revision + 1;
END;
""")

    def ledger(agent_id):
        return f"""SELECT s.id FROM sessions s INDEXED BY idx_finished_roster_subagent_id
          WHERE s.source = 'subagent' AND {subagent} = {agent_id}
          UNION
          SELECT s.id FROM sessions s INDEXED BY idx_finished_roster_noncanonical_agent
          WHERE s.source = 'subagent' AND {noncanonical_agent('s.model_config')}
            AND ({legacy_config('s.model_config')} OR {last_text('s', 'subagent_id')} = {agent_id})"""

    def ledger_conflict():
        return ("SELECT subagent_id FROM resumable_subagents WHERE rowid = new.rowid "
                "AND subagent_id IS NOT new.subagent_id")

    def brief(row, source):
        return f"""SELECT s.id FROM {source} WHERE s.id = {row}.session_id AND s.source = 'subagent'
          AND {row}.active = 1 AND NOT EXISTS (
              SELECT 1 FROM messages m WHERE m.session_id = s.id AND m.active = 1 AND m.id < {row}.id
          ) AND COALESCE(trim({last_text('s', 'delegate_goal')}, {whitespace}), '') = ''"""

    def message_conflict():
        return brief('replaced', 'messages replaced CROSS JOIN sessions s') + ' AND replaced.id = new.id'

    def trash(key):
        sid = f"substr({key}, {len(TRASH_PREFIX) + 1})"
        return (f"SELECT id FROM sessions WHERE id = {sid} AND source = 'subagent' UNION {children(sid)}")

    def trash_conflict():
        return f"SELECT key FROM state_meta WHERE rowid = new.rowid AND key IS NOT new.key AND key GLOB '{TRASH_PREFIX}*'"

    def is_compressed(row):
        return f"({row}.end_reason IS 'compression')"

    delegate = marker('s', 'delegate_from')
    subagent = marker('s', 'subagent_id')
    spaces = (*range(33), 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)
    whitespace = 'char(' + ','.join(str(i) for i in spaces if chr(i).isspace()) + ')'
    triggers = []
    layout_updates = 'UPDATE OF id, source, parent_session_id, model_config, end_reason, ended_at, started_at'
    updates = layout_updates + ', model, tool_call_count'
    topology = ' OR '.join((columns('id', 'parent_session_id', 'source'), changed(lambda row: marker(row, 'delegate_from')),
                            changed(is_compressed)))
    row_changed = columns('ended_at', 'started_at', 'end_reason', 'model', 'tool_call_count', 'model_config')
    projected_parent = (f"{columns('id', 'source')} OR (old.model_config IS NOT new.model_config AND "
                        f"({legacy_config('old.model_config')} OR {legacy_config('new.model_config')} OR "
                        f"{changed(lambda row: last_text(row, 'subagent_id'))}))")
    rowid_columns = "rowid, _rowid_, oid"
    insert_conflicts, insert_children = session_conflicts(exclude_old=False)
    add('session_replace_insert', 'BEFORE INSERT', 'sessions', f"EXISTS ({insert_conflicts})",
        insert_conflicts, insert_children, layout=True)
    update_conflicts, update_children = session_conflicts(exclude_old=True)
    add('session_replace_update', f'BEFORE UPDATE OF id, title, {rowid_columns}', 'sessions',
        f"({columns('id', 'title', 'rowid')}) AND EXISTS ({update_conflicts})", update_conflicts, update_children, layout=True)
    add('session_insert', 'AFTER INSERT', 'sessions', relevant('new'),
        'SELECT new.id', children('new.id') + " AND new.source = 'subagent'", layout=True)
    add('session_delete', 'BEFORE DELETE', 'sessions', relevant('old'),
        'SELECT old.id', children('old.id') + " AND old.source = 'subagent'", layout=True)
    add('session_before_update', f'BEFORE {layout_updates}', 'sessions', f"({relevant('old')}) AND ({topology})",
        'SELECT old.id', children('old.id') + " AND old.source = 'subagent' AND old.id IS NOT new.id", layout=True)
    add('layout_session_update', f'AFTER {layout_updates}', 'sessions',
        f"(({relevant('old')}) OR ({relevant('new')})) AND (({topology}) OR "
        f"(new.source = 'subagent' AND ({columns('started_at', 'ended_at')} OR "
        f"{changed(lambda row: marker(row, 'subagent_id'))})))",
        'SELECT new.id', counter='finished_roster_layout')
    add('session_update', f'AFTER {updates}', 'sessions',
        f"(({relevant('old')}) OR ({relevant('new')})) AND (({topology}) OR "
        f"((old.source = 'subagent' OR new.source = 'subagent') AND ({row_changed})))",
        'SELECT new.id', f"{children('new.id')} AND ({projected_parent})")
    for operation in ('INSERT', f'UPDATE OF {rowid_columns}'):
        suffix = operation.split()[0].lower()
        add(f'ledger_replace_{suffix}', f'BEFORE {operation}', 'resumable_subagents',
            f"EXISTS ({ledger_conflict()})", ledger(f'({ledger_conflict()})'))
        add(f'trash_replace_{suffix}', f'BEFORE {operation}', 'state_meta',
            f"EXISTS ({trash_conflict()})", trash(f'({trash_conflict()})'))
    add('ledger_insert', 'AFTER INSERT', 'resumable_subagents', '1', ledger('new.subagent_id'))
    add('ledger_delete', 'AFTER DELETE', 'resumable_subagents', '1', ledger('old.subagent_id'))
    without_workspace = changed(lambda row: f"json_remove({row}.record_json, '$.cwd', '$.repo_baselines')")
    add('ledger_update', 'AFTER UPDATE OF subagent_id, state, stop_cause, record_json', 'resumable_subagents',
        f"{columns('subagent_id', 'state', 'stop_cause')} OR (old.record_json IS NOT new.record_json AND "
        f"CASE WHEN json_valid(old.record_json) AND json_valid(new.record_json) THEN {without_workspace} ELSE 1 END)",
        ledger('old.subagent_id'), ledger('new.subagent_id'))
    add('message_replace_insert', 'BEFORE INSERT', 'messages', f"EXISTS ({message_conflict()})", message_conflict())
    add('message_replace_update', f'BEFORE UPDATE OF id, {rowid_columns}', 'messages',
        f"old.id IS NOT new.id AND EXISTS ({message_conflict()})", message_conflict())
    add('message_insert', 'AFTER INSERT', 'messages', 'new.active = 1', brief('new', 'sessions s'))
    add('message_delete', 'AFTER DELETE', 'messages', 'old.active = 1', brief('old', 'sessions s'))
    add('message_update', f'AFTER UPDATE OF id, session_id, role, content, active, {rowid_columns}', 'messages',
        columns('id', 'session_id', 'role', 'content', 'active'), brief('old', 'sessions s'), brief('new', 'sessions s'))
    old_trash = f"old.key GLOB '{TRASH_PREFIX}*'"
    new_trash = f"new.key GLOB '{TRASH_PREFIX}*'"
    add('trash_insert', 'AFTER INSERT', 'state_meta', new_trash, trash('new.key'))
    add('trash_delete', 'AFTER DELETE', 'state_meta', old_trash, trash('old.key'))
    add('trash_update', 'AFTER UPDATE OF key', 'state_meta', f"old.key IS NOT new.key AND ({old_trash} OR {new_trash})",
        f"SELECT id FROM ({trash('old.key')}) WHERE {old_trash}", f"SELECT id FROM ({trash('new.key')}) WHERE {new_trash}")
    return f"""
CREATE TABLE IF NOT EXISTS finished_roster_layout (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS finished_roster_revisions (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_finished_roster_subagent_id
    ON sessions({_sql_json_extract('model_config', '$._subagent_id')}) WHERE source = 'subagent';
CREATE INDEX IF NOT EXISTS idx_finished_roster_noncanonical_agent
    ON sessions(id) WHERE source = 'subagent' AND {noncanonical_agent('model_config')};
""" + ''.join(triggers)


def _cron_history_revision_sql() -> tuple[str, dict[str, str]]:
    """Fence each job's rich pages, including implicit REPLACE deletes with recursive triggers off.

    Ambiguous admissions share a bucket up to the first colon. A random generation also fences
    rollback, restore, and divergent copies of a database that started at the same revision.
    The NULL bucket identifies the store even on upgrades without store_instance_id. Seed it at
    table creation so a settled open doesn't take a write lock.
    """
    principal = _sql_literal(CRON_PRINCIPAL_ID)
    policy = 'gateway.local_policy.v1:'
    request = f'substr(request_id, {len(CRON_REQUEST_PREFIX) + 1})'
    legacy_job = f"substr(sid, {len('cron_') + 1}, length(sid) - {len('cron__YYYYmmdd_HHMMSS')})"
    triggers = {}

    def add(table, operation, sources, *, columns='', when='1'):
        name = f'cron_history_{table}_{operation.lower()}'
        affected = ' UNION ALL '.join(sources)
        if table == 'session_admissions':
            jobs = f'SELECT {request} AS job FROM ({affected}) WHERE principal_id = {principal}'
        else:
            jobs = f"""WITH affected(sid) AS ({affected})
                SELECT {legacy_job} AS job FROM affected WHERE sid GLOB 'cron_*'
                UNION ALL
                SELECT {request} FROM affected CROSS JOIN session_admissions
                WHERE principal_id = {principal} AND target_session_id = sid"""
        triggers[name] = f"""CREATE TRIGGER IF NOT EXISTS {name}
BEFORE {operation}{columns} ON {table} WHEN {when}
BEGIN
    INSERT INTO cron_history_revisions(bucket, revision)
    SELECT substr(job, 1, instr(job || ':', ':') - 1), randomblob(16)
    FROM ({jobs}) WHERE job IS NOT NULL
    ON CONFLICT(bucket) DO UPDATE SET revision = excluded.revision;
END;
"""

    def cron_session(sid):
        return f"SELECT id FROM sessions WHERE id = {sid} AND source = 'cron'"

    for op, rows in [('INSERT', ('new',)), ('DELETE', ('old',)), ('UPDATE', ('old', 'new'))]:
        sessions = [f"SELECT {row}.id WHERE {row}.source = 'cron'" for row in rows]
        messages = [cron_session(f'{row}.session_id') for row in rows]
        admissions = [f'SELECT {row}.principal_id AS principal_id, {row}.request_id AS request_id' for row in rows]
        policies = [cron_session(f'substr({row}.key, {len(policy) + 1})') + f" AND {row}.key GLOB '{policy}*'"
                    for row in rows]
        prompts = [f"SELECT id FROM sessions WHERE source = 'cron' AND system_prompt_hash = {row}.hash"
                   for row in rows]
        if 'new' in rows:
            sessions.extend([cron_session('new.id'),
                             "SELECT id FROM sessions WHERE source = 'cron' AND title = new.title",
                             "SELECT id FROM sessions WHERE source = 'cron' AND rowid = new.rowid"])
            messages.append(cron_session('(SELECT session_id FROM messages WHERE id = new.id)'))
            admissions.append('SELECT principal_id, request_id FROM session_admissions '
                              'WHERE seq = new.seq OR admission_id = new.admission_id')
            policies.append(cron_session(f'(SELECT substr(key, {len(policy) + 1}) FROM state_meta '
                                         f"WHERE rowid = new.rowid AND key GLOB '{policy}*')"))
            prompts.append("SELECT id FROM sessions WHERE source = 'cron' AND system_prompt_hash = "
                           "(SELECT hash FROM system_prompts WHERE rowid = new.rowid)")
        rowids = ', rowid, _rowid_, oid'
        session_guard = ("old.source = 'cron' OR new.source = 'cron' OR new.id IS NOT old.id OR "
                         "new.title IS NOT old.title OR new.rowid IS NOT old.rowid")
        add('sessions', op, sessions, when=session_guard if op == 'UPDATE' else '1')
        add('messages', op, messages, when="EXISTS (" + " UNION ALL ".join(messages) + ")",
            columns=' OF id, session_id, role, content, display_kind, timestamp' + rowids if op == 'UPDATE' else '')
        add('session_admissions', op, admissions,
            columns=' OF seq, admission_id, principal_id, request_id, target_session_id' + rowids if op == 'UPDATE' else '')
        policy_guard = [f"{row}.key GLOB '{policy}*'" for row in rows]
        if op == 'INSERT':
            policy_guard.append(f"EXISTS (SELECT 1 FROM state_meta WHERE rowid = new.rowid AND key GLOB '{policy}*')")
        elif op == 'UPDATE':
            policy_guard.append('new.rowid IS NOT old.rowid')
        add('state_meta', op, policies, when=' OR '.join(policy_guard))
        add('system_prompts', op, prompts)
    definitions = {name: sql.replace('IF NOT EXISTS ', '', 1).rstrip(';\n') for name, sql in triggers.items()}
    return """
CREATE TABLE IF NOT EXISTS cron_history_revisions AS SELECT NULL AS bucket, randomblob(16) AS revision;
CREATE UNIQUE INDEX IF NOT EXISTS idx_cron_history_bucket ON cron_history_revisions(bucket);
CREATE INDEX IF NOT EXISTS idx_cron_history_prompt ON sessions(system_prompt_hash) WHERE source = 'cron';
""" + ''.join(f'DROP TRIGGER IF EXISTS {name};\n{sql}' for name, sql in triggers.items()), definitions


_CRON_HISTORY_SQL, CRON_HISTORY_TRIGGERS = _cron_history_revision_sql()
DEFERRED_INDEX_SQL += _session_projection_revision_sql() + _finished_roster_revision_sql() + _CRON_HISTORY_SQL


# ── Deferred FTS rebuild bookkeeping (schema v23) ──
# While a background index rebuild is pending, two state_meta keys define
# which message rows are currently IN the FTS indexes:
#
#   fts_rebuild_high_water  H — MAX(messages.id) at the moment the old
#                                indexes were dropped
#   fts_rebuild_progress    P — highest id the chunked backfill has indexed
#
# A row is indexed iff  id <= P  (backfilled)  OR  id > H  (inserted after
# the drop; ids are AUTOINCREMENT so new rows are always > H and the insert
# triggers index them live).  Rows in (P, H] are not yet indexed.
#
# Every trigger below gates on that same predicate: firing an FTS5
# external-content 'delete' for a row that is NOT in the index corrupts the
# index, and skipping it for a row that IS indexed leaves a stale entry.
# When no rebuild is pending both keys are absent and COALESCE turns the
# predicate into a tautology (id > -1 OR id <= -1), i.e. normal operation.
# The two state_meta PK probes per write are negligible next to the FTS
# insert itself.
#
# messages_fts_src: the base word index no longer reads raw `messages` as its
# external content. Tool rows are indexed as a bounded prefix, so the index
# must read that SAME projection back or FTS5's 'integrity-check' / 'delete'
# commands disagree with the stored tokens and corrupt the index (the
# recurring fts5 checksum-mismatch drift: the projection used to depend on a
# moving state_meta high-water key). The view/trigger/backfill all share the
# one expression in `_fts_indexed_content_sql` — a fixed per-row function
# with no marker lookups — so the boundary can never move again.
FTS_SQL = f"""
-- Stable projection the base word index reads and writes through: the view
-- computes EXACTLY what the triggers/backfill insert, so 'rebuild' and the
-- integrity checker always agree with the stored index.
CREATE VIEW IF NOT EXISTS messages_fts_src AS
    SELECT id,
           CASE WHEN role = 'tool'
                THEN substr(COALESCE(content, ''), 1, {FTS_TOOL_CONTENT_PREFIX_CHARS})
                ELSE content END AS content,
           tool_name, tool_calls
    FROM messages;

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    tool_name,
    tool_calls,
    content='messages_fts_src',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages
WHEN (new.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                         WHERE key = 'fts_rebuild_high_water'), -1)
   OR new.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                          WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts(rowid, content, tool_name, tool_calls)
    VALUES (
        new.id,
        {_FTS_NEW_INDEXED_CONTENT_SQL},
        new.tool_name,
        new.tool_calls
    );
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages
WHEN (old.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                         WHERE key = 'fts_rebuild_high_water'), -1)
   OR old.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                          WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, tool_name, tool_calls)
    VALUES (
        'delete',
        old.id,
        {_FTS_OLD_INDEXED_CONTENT_SQL},
        old.tool_name,
        old.tool_calls
    );
END;

-- UPDATE OF skips the trigger entirely for non-content column writes
-- (status/compacted/observed/etc.), which is stronger than the WHEN gate
-- alone and avoids FTS I/O saturation on large state.db (#68858 / #73639).
CREATE TRIGGER IF NOT EXISTS messages_fts_update
AFTER UPDATE OF content, tool_name, tool_calls, role ON messages
WHEN (old.content IS NOT new.content
    OR old.tool_name IS NOT new.tool_name
    OR old.tool_calls IS NOT new.tool_calls
    OR old.role IS NOT new.role)
   AND (old.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                           WHERE key = 'fts_rebuild_high_water'), -1)
     OR old.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                            WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, tool_name, tool_calls)
    VALUES (
        'delete',
        old.id,
        {_FTS_OLD_INDEXED_CONTENT_SQL},
        old.tool_name,
        old.tool_calls
    );
    INSERT INTO messages_fts(rowid, content, tool_name, tool_calls)
    VALUES (
        new.id,
        {_FTS_NEW_INDEXED_CONTENT_SQL},
        new.tool_name,
        new.tool_calls
    );
END;
"""


# Trigram FTS5 table for CJK substring search.  The default unicode61
# tokenizer splits CJK characters into individual tokens, breaking phrase
# matching.  The trigram tokenizer creates overlapping 3-byte sequences so
# substring queries work natively for any script (CJK, Thai, etc.).
#
# The trigram index is the most expensive index in state.db (~2.6x the size
# of the text it covers). Tool output (~90% of message bytes, machine noise)
# and cron transcripts are excluded: the index reads through
# ``messages_fts_trigram_src``, a view that skips both classes. They stay
# fully stored in ``messages`` and searchable via the standard
# ``messages_fts`` index; they just don't get trigram (CJK substring)
# treatment. ``search_messages`` routes explicit tool/cron CJK searches to
# LIKE for the same reason. Structured ``tool_calls`` JSON likewise stays
# searchable through ``messages_fts``; excluding it here avoids indexing
# repetitive JSON syntax as trigrams (FTS_STORAGE_VERSION 2).
#
# Delegate-child (subagent) transcripts are excluded the same way (v30):
# on a fan-out-heavy install they were ~70% of all message bytes and
# ``session_search`` hides ``source='subagent'`` sessions anyway. A child
# is recognised by its source OR by the ``_delegate_from`` creation marker
# (children spawned under a gateway turn inherit the gateway's source).
# Compression/branch continuations of interactive sessions also carry
# ``parent_session_id`` but NOT the marker, so they stay trigram-indexed.
FTS_TRIGRAM_EXCLUDED_SOURCES = ("cron", "subagent")

def fts_trigram_session_sql(alias: str = "") -> str:
    """Predicate over a ``sessions`` row selecting sessions whose rows belong in
    the trigram index; ``alias`` qualifies every column for joins. Shared by the
    view, the sync triggers, and the deferred-backfill INSERT ... SELECTs so they
    can never disagree about the index boundary."""
    q = f"{alias}." if alias else ""
    return (
        f"{q}source NOT IN ("
        + ", ".join(f"'{src}'" for src in FTS_TRIGRAM_EXCLUDED_SOURCES)
        + f") AND {_sql_json_extract(q + 'model_config', '$._delegate_from')} IS NULL"
    )


FTS_TRIGRAM_SESSION_SQL = fts_trigram_session_sql()


FTS_TRIGRAM_SQL = f"""
CREATE VIEW IF NOT EXISTS messages_fts_trigram_src AS
    SELECT m.id, m.role, m.content, m.tool_name
    FROM messages AS m
    JOIN sessions AS s ON s.id = m.session_id
    WHERE m.role <> 'tool' AND {fts_trigram_session_sql('s')};

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts_trigram USING fts5(
    content,
    tool_name,
    content='messages_fts_trigram_src',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_insert AFTER INSERT ON messages
WHEN new.role <> 'tool'
   AND EXISTS (SELECT 1 FROM sessions
               WHERE id = new.session_id AND {FTS_TRIGRAM_SESSION_SQL})
   AND (new.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                           WHERE key = 'fts_rebuild_high_water'), -1)
     OR new.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                            WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts_trigram(rowid, content, tool_name)
    VALUES (new.id, new.content, new.tool_name);
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_delete AFTER DELETE ON messages
WHEN old.role <> 'tool'
   AND EXISTS (SELECT 1 FROM sessions
               WHERE id = old.session_id AND {FTS_TRIGRAM_SESSION_SQL})
   AND (old.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                           WHERE key = 'fts_rebuild_high_water'), -1)
     OR old.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                            WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts_trigram(messages_fts_trigram, rowid, content, tool_name)
    VALUES ('delete', old.id, old.content, old.tool_name);
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_update
AFTER UPDATE OF content, tool_name, role ON messages
WHEN (old.content IS NOT new.content
    OR old.tool_name IS NOT new.tool_name
    OR old.role IS NOT new.role)
   AND (old.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                           WHERE key = 'fts_rebuild_high_water'), -1)
     OR old.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta
                            WHERE key = 'fts_rebuild_progress'), -1))
BEGIN
    INSERT INTO messages_fts_trigram(messages_fts_trigram, rowid, content, tool_name)
    SELECT 'delete', old.id, old.content, old.tool_name
    WHERE old.role <> 'tool'
      AND EXISTS (SELECT 1 FROM sessions
                  WHERE id = old.session_id AND {FTS_TRIGRAM_SESSION_SQL});
    INSERT INTO messages_fts_trigram(rowid, content, tool_name)
    SELECT new.id, new.content, new.tool_name
    WHERE new.role <> 'tool'
      AND EXISTS (SELECT 1 FROM sessions
                  WHERE id = new.session_id AND {FTS_TRIGRAM_SESSION_SQL});
END;
"""

# Set when a base/trigram FTS index was detached after runtime corruption; startup must rebuild the complete
# index before reinstalling sync triggers (rows written while they were absent leave an unknown gap).
FTS_STALE_KEY = "fts_stale"

# Durable diagnostic for stale FTS recovery blocked across process restarts.
FTS_REBUILD_DEFERRAL_KEY = "fts_rebuild_deferral"


# ── Legacy (v22 / inline-content) FTS DDL ──────────────────────────────
# Used ONLY to keep an existing pre-v23 install's search working and its
# triggers repairable UNTIL the user opts into `hermes db optimize`. This is
# the exact inline shape v11..v22 shipped: each virtual table stores its own
# copy of ``content || tool_name || tool_calls`` and the trigram table indexes
# every row (including role='tool'). We never CREATE these on a fresh install —
# fresh installs are born on the v23 external-content schema above. These
# constants exist so a legacy DB is never accidentally handed the v23 DDL
# (which would create the external-content trigram source VIEW and leave the
# DB in a mixed, broken state). `optimize_fts_storage()` is what migrates a
# legacy DB to the v23 shape.
LEGACY_FTS_SQL = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content
);

CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (
        new.id,
        COALESCE({_FTS_NEW_INDEXED_CONTENT_SQL}, '')
        || ' ' || COALESCE(new.tool_name, '') || ' ' || COALESCE(new.tool_calls, '')
    );
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_update
AFTER UPDATE OF content, tool_name, tool_calls, role ON messages BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
    INSERT INTO messages_fts(rowid, content) VALUES (
        new.id,
        COALESCE({_FTS_NEW_INDEXED_CONTENT_SQL}, '')
        || ' ' || COALESCE(new.tool_name, '') || ' ' || COALESCE(new.tool_calls, '')
    );
END;
"""


LEGACY_FTS_TRIGRAM_SQL = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts_trigram USING fts5(
    content,
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_insert AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts_trigram(rowid, content) VALUES (
        new.id,
        COALESCE({_FTS_NEW_INDEXED_CONTENT_SQL}, '')
        || ' ' || COALESCE(new.tool_name, '') || ' ' || COALESCE(new.tool_calls, '')
    );
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_delete AFTER DELETE ON messages BEGIN
    DELETE FROM messages_fts_trigram WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_trigram_update
AFTER UPDATE OF content, tool_name, tool_calls, role ON messages BEGIN
    DELETE FROM messages_fts_trigram WHERE rowid = old.id;
    INSERT INTO messages_fts_trigram(rowid, content) VALUES (
        new.id,
        COALESCE({_FTS_NEW_INDEXED_CONTENT_SQL}, '')
        || ' ' || COALESCE(new.tool_name, '') || ' ' || COALESCE(new.tool_calls, '')
    );
END;
"""


_FTS_DDL_TABLES = ("messages_fts", "messages_fts_trigram")


def _stored_form(sql: str) -> str:
    """``sqlite_master.sql`` as compared here: whitespace collapsed, none kept around parentheses and commas (the
    same definition written with different spacing is the same layout), and the object name unquoted (an ALTER
    TABLE RENAME round trip stores it as ``"name"`` without changing the layout)."""
    collapsed = re.sub(r"\s*([(),])\s*", r"\1", " ".join((sql or "").split()))
    return re.sub(r'^CREATE (VIRTUAL TABLE|VIEW) "([^"]+)"', r"CREATE \1 \2", collapsed)


def _expected_stored_sql(ddl: str, kind: str, name: str) -> str:
    """The stored form of the ``CREATE <kind> IF NOT EXISTS <name>`` statement in *ddl* (``IF NOT EXISTS``
    and ``;`` dropped), i.e. what ``sqlite_master.sql`` holds once the DDL has run."""
    start = ddl.index(f"CREATE {kind} IF NOT EXISTS {name} ")
    end = ddl.index(";", start)
    return _stored_form(ddl[start:end].replace(" IF NOT EXISTS", "", 1))


def _expected_vtable_sql(ddl: str, table: str) -> str:
    return _expected_stored_sql(ddl, "VIRTUAL TABLE", table)


# Every stored definition a released version has created, oldest first; the LAST entry is the one this code
# creates. optimize-storage rebuilds only the older entries: an unrecognised definition (a newer release's, after
# a downgrade) is left alone. Literal on purpose: a change to FTS_SQL / FTS_TRIGRAM_SQL fails
# test_the_layout_registry_ends_with_the_shipping_ddl until its new form is appended here, which keeps the
# previous form recognisable as old.
FTS_VTABLE_LAYOUTS: dict[str, tuple[str, ...]] = {
    "messages_fts": (
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content,content=messages,content_rowid=id)",
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content)",
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,content='messages',"
        "content_rowid='id')",
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,"
        "content='messages_fts_src',content_rowid='id')",
    ),
    "messages_fts_trigram": (
        "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,content=messages,content_rowid=id,"
        "tokenize='trigram')",
        "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tokenize='trigram')",
        "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tool_name,tool_calls,"
        "content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')",
        "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tool_name,"
        "content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')",
    ),
}


def _stored_vtables(cursor: sqlite3.Cursor) -> dict[str, str]:
    rows = cursor.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)", _FTS_DDL_TABLES).fetchall()
    return {name: _stored_form(sql) for name, sql in rows}


def _is_older_layout(table: str, stored: str) -> bool:
    """A definition an earlier release created. The two shape checks keep every store the pre-registry code
    treated as old (any base index without ``tool_name``, any trigram with ``tool_calls``) on the opt-in path."""
    if stored in FTS_VTABLE_LAYOUTS[table][:-1]:
        return True
    if table == "messages_fts":
        return "tool_name" not in stored
    return "tool_calls" in stored.lower()


def base_index_recognised(cursor: sqlite3.Cursor) -> bool:
    """``messages_fts`` holds a definition this code or an earlier release created; the open-time realign
    replaces nothing else."""
    return _stored_vtables(cursor).get("messages_fts") in FTS_VTABLE_LAYOUTS["messages_fts"]


def base_index_realigned_on_open(stored: str) -> bool:
    """External-content base index not reading ``messages_fts_src``: the next read-write open rebuilds it from
    the current DDL (``_migrate_misaligned_fts_source``), so it is never opt-in work."""
    return "tool_name" in stored and "messages_fts_src" not in stored


def fts_layout_drift(cursor: sqlite3.Cursor) -> list[str]:
    """FTS tables on an older release's definition that only ``optimize-storage`` replaces; empty otherwise.

    Shared by the update notice, doctor and optimize-storage's demote decision. An absent table is not drift
    (the trigram index is optional; the base index is created on open), nor is a base index the next open
    realigns, nor a definition this code does not recognise.
    """
    return [table for table, stored in _stored_vtables(cursor).items()
            if _is_older_layout(table, stored)
            and not (table == "messages_fts" and base_index_realigned_on_open(stored))]


def fts_layout_current(cursor: sqlite3.Cursor) -> bool:
    """True when every present FTS table, and the base index's source view, is exactly what this code creates:
    the only state the ``fts_storage_version`` stamp may be written over."""
    stored = _stored_vtables(cursor)
    if any(sql != FTS_VTABLE_LAYOUTS[table][-1] for table, sql in stored.items()):
        return False
    if "messages_fts" not in stored:
        return True
    row = cursor.execute("SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'messages_fts_src'").fetchone()
    return row is not None and _stored_form(row[0]) == _expected_stored_sql(FTS_SQL, "VIEW", "messages_fts_src")


def base_source_view_is_stale(cursor: sqlite3.Cursor) -> bool:
    """``messages_fts_src`` exists but differs from what this code creates (``CREATE VIEW IF NOT EXISTS`` never
    replaces it)."""
    row = cursor.execute("SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'messages_fts_src'").fetchone()
    return row is not None and _stored_form(row[0]) != _expected_stored_sql(FTS_SQL, "VIEW", "messages_fts_src")


# FTS5 shadow tables the virtual-table engine owns. `sqlite3 .recover` re-emits them
# as ordinary tables but cannot re-emit the CREATE VIRTUAL TABLE row, so every later
# CREATE VIRTUAL TABLE fails with "fts5: error creating shadow table <name>: table
# already exists" until the orphans are dropped (#103840).
_FTS5_SHADOW_SUFFIXES = ("content", "data", "docsize", "idx", "config")


def _drop_orphan_fts_shadow_tables(cursor: sqlite3.Cursor, families: Sequence[str]) -> list[str]:
    """Drop, per family, shadow tables whose virtual table row is absent from sqlite_master.

    Matches exact shadow names only (never a prefix LIKE, so the base family cannot reach
    ``messages_fts_trigram_*``) and leaves a family alone whenever its vtable is live. The
    shadows are derived index state; the caller recreates and rebuilds from ``messages``.
    Returns the families that were repaired.
    """
    repaired: list[str] = []
    for family in families:
        vtable_live = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? "
            "AND sql LIKE 'CREATE VIRTUAL TABLE%'",
            (family,),
        ).fetchone()
        if vtable_live:
            continue
        shadows = [f"{family}_{suffix}" for suffix in _FTS5_SHADOW_SUFFIXES]
        orphans = [row[0] for row in cursor.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({','.join('?' for _ in shadows)})",
            shadows,
        ).fetchall()]
        if not orphans:
            continue
        for name in orphans:
            cursor.execute(f'DROP TABLE "{name}"')
        logger.warning(
            "Dropped orphan FTS5 shadow tables of %s (%s); the index is recreated from messages",
            family, ", ".join(orphans),
        )
        repaired.append(family)
    return repaired
