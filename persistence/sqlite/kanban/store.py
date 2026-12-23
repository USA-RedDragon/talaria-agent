"""SQLite implementation of shared Kanban boards."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from persistence.kanban.types import KanbanCorruption, KanbanStorageError

from . import (
    claims,
    kanban_db as kb,
    kanban_db_boards as boards,
    kanban_db_connect as connections,
    kanban_db_dispatch as dispatcher,
    kanban_db_graph as graph,
    kanban_db_notify as notify,
    kanban_db_workspace as workspaces,
    kanban_swarm as swarm,
    kanban_transfer as transfer,
    transitions,
    views,
)


@contextmanager
def _translate_driver_error():
    try:
        yield
    except sqlite3.Error as exc:
        code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF
        if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB) or any(
            marker in str(exc).lower() for marker in ("file is not a database", "database disk image is malformed")
        ):
            raise KanbanCorruption(str(exc)) from exc
        raise KanbanStorageError(str(exc)) from exc


def _verb(module, name):
    def operation(self, *args, **kwargs):
        with _translate_driver_error():
            return getattr(module, name)(self._board, *args, **kwargs)

    operation.__name__ = name
    return operation


def _store_verb(module, name):
    def operation(self, *args, **kwargs):
        with _translate_driver_error():
            return getattr(module, name)(*args, **kwargs)

    operation.__name__ = name
    return operation


class SQLiteKanbanBoard:
    def __init__(self, connection: sqlite3.Connection):
        self._board = connection

    def close(self) -> None:
        with _translate_driver_error():
            self._board.close()

    add_attachment = _verb(kb, "add_attachment")
    add_comment = _verb(kb, "add_comment")
    archive_task = _verb(kb, "archive_task")
    assign_task = _verb(kb, "assign_task")
    block_task = _verb(kb, "block_task")
    board_stats = _verb(kb, "board_stats")
    build_worker_context = _verb(kb, "build_worker_context")
    child_ids = _verb(kb, "child_ids")
    claim_task = _verb(kb, "claim_task")
    complete_task = _verb(kb, "complete_task")
    create_task = _verb(kb, "create_task")
    current_run_started_ats = _verb(kb, "current_run_started_ats")
    delete_archived_task = _verb(kb, "delete_archived_task")
    delete_attachment = _verb(kb, "delete_attachment")
    delete_task = _verb(kb, "delete_task")
    edit_task = _verb(kb, "edit_task")
    gc_events = _verb(kb, "gc_events")
    get_attachment = _verb(kb, "get_attachment")
    get_run = _verb(kb, "get_run")
    get_task = _verb(kb, "get_task")
    goal_run_status = _verb(kb, "goal_run_status")
    heartbeat_claim = _verb(kb, "heartbeat_claim")
    known_assignees = _verb(kb, "known_assignees")
    latest_run = _verb(kb, "latest_run")
    latest_summaries = _verb(kb, "latest_summaries")
    latest_summary = _verb(kb, "latest_summary")
    link_tasks = _verb(kb, "link_tasks")
    list_attachments = _verb(kb, "list_attachments")
    list_comments = _verb(kb, "list_comments")
    list_comments_after = _verb(kb, "list_comments_after")
    list_events = _verb(kb, "list_events")
    list_runs = _verb(kb, "list_runs")
    list_tasks = _verb(kb, "list_tasks")
    notify_task_updated = _verb(kb, "notify_task_updated")
    parent_ids = _verb(kb, "parent_ids")
    promote_task = _verb(kb, "promote_task")
    reassign_task = _verb(kb, "reassign_task")
    reclaim_task = _verb(kb, "reclaim_task")
    recompute_ready = _verb(kb, "recompute_ready")
    reopen_review_task = _verb(kb, "reopen_review_task")
    request_changes = _verb(kb, "request_changes")
    request_review = _verb(kb, "request_review")
    schedule_task = _verb(kb, "schedule_task")
    set_model_override = _verb(kb, "set_model_override")
    set_reasoning_effort = _verb(kb, "set_reasoning_effort")
    specify_triage_task = _verb(kb, "specify_triage_task")
    store_attachment_bytes = _verb(kb, "store_attachment_bytes")
    task_graph_context = _verb(kb, "task_graph_context")
    task_graph_contexts = _verb(kb, "task_graph_contexts")
    unblock_task = _verb(kb, "unblock_task")
    unlink_tasks = _verb(kb, "unlink_tasks")
    unsatisfied_parents = _verb(kb, "unsatisfied_parents")

    _record_task_failure = _verb(dispatcher, "_record_task_failure")
    adopt_worker_pid = _verb(dispatcher, "adopt_worker_pid")
    dispatch_once = _verb(dispatcher, "dispatch_once")
    has_spawnable_ready = _verb(dispatcher, "has_spawnable_ready")
    has_spawnable_review = _verb(dispatcher, "has_spawnable_review")
    heartbeat_worker = _verb(dispatcher, "heartbeat_worker")

    add_notify_sub = _verb(notify, "add_notify_sub")
    advance_notify_cursor = _verb(notify, "advance_notify_cursor")
    claim_unseen_events_for_sub = _verb(notify, "claim_unseen_events_for_sub")
    list_notify_subs = _verb(notify, "list_notify_subs")
    purge_stale_done_notify_subs = _verb(notify, "purge_stale_done_notify_subs")
    record_notify_ping = _verb(notify, "record_notify_ping")
    remove_notify_sub = _verb(notify, "remove_notify_sub")
    retarget_notify_subs = _verb(notify, "retarget_notify_subs")
    rewind_notify_cursor = _verb(notify, "rewind_notify_cursor")

    _defer_shared_workspace_cleanup = _verb(workspaces, "_defer_shared_workspace_cleanup")
    _defer_shared_worktree_cleanup = _verb(workspaces, "_defer_shared_worktree_cleanup")
    set_workspace_path = _verb(workspaces, "set_workspace_path")

    create_swarm = _verb(swarm, "create_swarm")
    latest_blackboard = _verb(swarm, "latest_blackboard")
    post_blackboard_update = _verb(swarm, "post_blackboard_update")

    decompose_triage_task = _verb(graph, "decompose_triage_task")

    claimed_task = _verb(claims, "claimed_task")
    owner_admission = _verb(claims, "owner_admission")
    review_attempt = _verb(claims, "review_attempt")
    admit_claim = _verb(claims, "admit_claim")
    bind_worker = _verb(claims, "bind_worker")
    submitter_identity = _verb(claims, "submitter_identity")
    worker_matches = _verb(claims, "worker_matches")
    record_worker_result = _verb(claims, "record_worker_result")
    record_worker_loss = _verb(claims, "record_worker_loss")
    worker_result = _verb(claims, "worker_result")
    claim_is_live = _verb(claims, "claim_is_live")

    diagnostic_inputs = _verb(views, "diagnostic_inputs")
    task_labels = _verb(views, "task_labels")
    board_rollups = _verb(views, "board_rollups")
    tenants = _verb(views, "tenants")
    parents_blocking_ready = _verb(views, "parents_blocking_ready")
    active_workers = _verb(views, "active_workers")
    status_counts = _verb(views, "status_counts")
    event_cursor = _verb(views, "event_cursor")
    events_after = _verb(views, "events_after")
    watch_events_after = _verb(views, "watch_events_after")
    archived_workspaces = _verb(views, "archived_workspaces")

    edit_task_text = _verb(transitions, "edit_task_text")
    move_task_status = _verb(transitions, "move_task_status")


class SQLiteKanbanStore:
    def first_board_with_work(self, statuses: tuple[str, ...]) -> str | None:
        if not statuses:
            return None
        marks = ",".join("?" * len(statuses))
        with _translate_driver_error():
            for meta in kb.list_boards(include_archived=False):
                slug = meta["slug"]
                path = kb.kanban_db_path(board=slug)
                if not path.exists():
                    continue
                with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
                    if conn.execute(f"SELECT 1 FROM tasks WHERE status IN ({marks}) LIMIT 1", statuses).fetchone():
                        return slug
        return None

    def open_board(self, db_path: Path | None = None, *, board: str | None = None,
                   read_only: bool = False) -> SQLiteKanbanBoard:
        with _translate_driver_error():
            if read_only:
                path = Path(db_path) if db_path is not None else kb.kanban_db_path(board)
                connection = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
                connection.row_factory = sqlite3.Row
            else:
                connection = connections.connect(db_path=db_path, board=board)
            return SQLiteKanbanBoard(connection)

    def worker_result_timeout(self) -> float:
        return (connections._BUSY_MAX_RETRIES + 1) * connections._resolve_busy_timeout_ms() / 1000

    _host_prefix = _store_verb(kb, "_host_prefix")
    attachments_root = _store_verb(kb, "attachments_root")
    board_exists = _store_verb(kb, "board_exists")
    gc_worker_logs = _store_verb(kb, "gc_worker_logs")
    get_current_board = _store_verb(kb, "get_current_board")
    kanban_db_path = _store_verb(kb, "kanban_db_path")
    kanban_home = _store_verb(kb, "kanban_home")
    list_profiles_on_disk = _store_verb(kb, "list_profiles_on_disk")
    pin_first_board_resolution = _store_verb(kb, "pin_first_board_resolution")
    read_worker_log = _store_verb(kb, "read_worker_log")
    scoped_current_board = _store_verb(kb, "scoped_current_board")
    set_current_board = _store_verb(kb, "set_current_board")
    task_attachments_dir = _store_verb(kb, "task_attachments_dir")
    worker_log_path = _store_verb(kb, "worker_log_path")
    workspaces_root = _store_verb(kb, "workspaces_root")

    create_board = _store_verb(boards, "create_board")
    list_boards = _store_verb(boards, "list_boards")
    read_board_metadata = _store_verb(boards, "read_board_metadata")
    remove_board = _store_verb(boards, "remove_board")
    write_board_metadata = _store_verb(boards, "write_board_metadata")

    init_db = _store_verb(connections, "init_db")
    repair_db = _store_verb(connections, "repair_db")

    _process_fingerprint = _store_verb(dispatcher, "_process_fingerprint")
    _worker_alive = _store_verb(dispatcher, "_worker_alive")
    _worker_profile_scope = _store_verb(dispatcher, "_worker_profile_scope")
    _worker_terminal_timeout_env = _store_verb(dispatcher, "_worker_terminal_timeout_env")
    dispatch_profile_allowlist_summary = _store_verb(dispatcher, "dispatch_profile_allowlist_summary")
    _dispatch_profile_allowlist = _store_verb(dispatcher, "_dispatch_profile_allowlist")
    _profile_exists_fn = _store_verb(dispatcher, "_profile_exists_fn")
    review_dispatch_enabled = _store_verb(dispatcher, "review_dispatch_enabled")
    reap_worker_zombies = _store_verb(dispatcher, "reap_worker_zombies")
    resolve_max_in_progress = _store_verb(dispatcher, "resolve_max_in_progress")
    run_daemon = _store_verb(dispatcher, "run_daemon")

    count_notify_subs = _store_verb(notify, "count_notify_subs")

    _cleanup_worktree_workspace = _store_verb(workspaces, "_cleanup_worktree_workspace")
    _git_toplevel = _store_verb(workspaces, "_git_toplevel")
    _is_managed_scratch_path = _store_verb(workspaces, "_is_managed_scratch_path")
    resolve_workspace = _store_verb(workspaces, "resolve_workspace")

    export_board = _store_verb(transfer, "export_board")
    import_board = _store_verb(transfer, "import_board")
