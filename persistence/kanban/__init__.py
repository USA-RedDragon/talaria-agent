"""Domain capabilities for shared Kanban boards.

Board handles are scoped to one board, and callers close them in the same
thread that opened them. The shared store selects boards and owns their
lifecycle; no capability accepts SQL, cursor, or transaction callback.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol

from .types import (
    DEFAULT_CLAIM_TTL_SECONDS,
    DEFAULT_FAILURE_LIMIT,
    Attachment,
    Comment,
    DispatchResult,
    Event,
    RepairResult,
    Run,
    SwarmCreated,
    SwarmWorkerSpec,
    Task,
)


class KanbanBoard(Protocol):
    def close(self) -> None: ...

    def add_attachment(
        self,
        task_id: str,
        *,
        filename: str,
        stored_path: str,
        content_type: Optional[str] = None,
        size: int = 0,
        uploaded_by: Optional[str] = None,
    ) -> int: ...
    def add_comment(self, task_id: str, author: str, body: str) -> int: ...
    def archive_task(self, task_id: str, *, signal_fn=None) -> bool: ...
    def assign_task(self, task_id: str, profile: Optional[str]) -> bool: ...
    def block_task(
        self,
        task_id: str,
        *,
        reason: Optional[str] = None,
        kind: Optional[str] = None,
        expected_run_id: Optional[int] = None,
    ) -> bool: ...
    def board_stats(self) -> dict: ...
    def build_worker_context(self, task_id: str) -> str: ...
    def child_ids(self, task_id: str) -> list[str]: ...
    def claim_task(
        self,
        task_id: str,
        *,
        ttl_seconds: Optional[int] = None,
        claimer: Optional[str] = None,
        expect_assignee: Optional[str] = None,
    ) -> Optional[Task]: ...
    def complete_task(
        self,
        task_id: str,
        *,
        result: Optional[str] = None,
        summary: Optional[str] = None,
        metadata: Optional[dict] = None,
        created_cards: Optional[Iterable[str]] = None,
        expected_run_id: Optional[int] = None,
        fire_lifecycle_hook: bool = True,
        force: bool = False,
    ) -> bool: ...
    def create_task(
        self,
        *,
        title: str,
        body: Optional[str] = None,
        assignee: Optional[str] = None,
        created_by: Optional[str] = None,
        workspace_kind: Optional[str] = None,
        workspace_path: Optional[str] = None,
        branch_name: Optional[str] = None,
        tenant: Optional[str] = None,
        priority: int = 0,
        parents: Iterable[str] = (),
        triage: bool = False,
        idempotency_key: Optional[str] = None,
        max_runtime_seconds: Optional[int] = None,
        skills: Optional[Iterable[str]] = None,
        max_retries: Optional[int] = None,
        model_override: Optional[str] = None,
        provider_override: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        goal_mode: bool = False,
        goal_max_turns: Optional[int] = None,
        initial_status: str = "running",
        session_id: Optional[str] = None,
        board: Optional[str] = None,
        project_id: Optional[str] = None,
        project_source_task_id: Optional[str] = None,
        creator_task_id: Optional[str] = None,
        completion_contract: Optional[str] = None,
    ) -> str: ...
    def current_run_started_ats(self, task_ids: Iterable[str]) -> dict[str, int]: ...
    def delete_archived_task(self, task_id: str) -> bool: ...
    def delete_attachment(self, attachment_id: int) -> Optional[Attachment]: ...
    def delete_task(self, task_id: str) -> bool: ...
    def edit_task(
        self,
        task_id: str,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        priority: Optional[int] = None,
        result: Optional[str] = None,
        summary: Optional[str] = None,
        metadata: Optional[dict] = None,
        board: Optional[str] = None,
    ) -> bool: ...
    def gc_events(self, *, older_than_seconds: int = 30 * 24 * 3600) -> int: ...
    def get_attachment(self, attachment_id: int) -> Optional[Attachment]: ...
    def get_run(self, run_id: int) -> Optional[Run]: ...
    def get_task(self, task_id: str) -> Optional[Task]: ...
    def goal_run_status(self, task_id: str, expected_run_id: Optional[int] = None) -> Optional[str]: ...
    def heartbeat_claim(
        self, task_id: str, *, ttl_seconds: Optional[int] = None, claimer: Optional[str] = None
    ) -> bool: ...
    def known_assignees(self) -> list[dict]: ...
    def latest_run(self, task_id: str) -> Optional[Run]: ...
    def latest_summaries(self, task_ids: Iterable[str]) -> dict[str, str]: ...
    def latest_summary(self, task_id: str) -> Optional[str]: ...
    def link_tasks(self, parent_id: str, child_id: str, *, expected_child_run_id: Optional[int] = None) -> bool: ...
    def list_attachments(self, task_id: str) -> list[Attachment]: ...
    def list_comments(self, task_id: str) -> list[Comment]: ...
    def list_comments_after(self, task_id: str, *, after_id: int = 0) -> list[Comment]: ...
    def list_events(self, task_id: str) -> list[Event]: ...
    def list_runs(
        self,
        task_id: str,
        *,
        include_active: bool = True,
        state_type: Optional[str] = None,
        state_name: Optional[str] = None,
    ) -> list[Run]: ...
    def list_tasks(
        self,
        *,
        assignee: Optional[str] = None,
        status: Optional[str] = None,
        tenant: Optional[str] = None,
        session_id: Optional[str] = None,
        include_archived: bool = False,
        limit: Optional[int] = None,
        order_by: Optional[str] = None,
        workflow_template_id: Optional[str] = None,
        current_step_key: Optional[str] = None,
    ) -> list[Task]: ...
    def notify_task_updated(
        self, task_id: str, changed_fields: Iterable[str], *, board: Optional[str] = None
    ) -> None: ...
    def parent_ids(self, task_id: str) -> list[str]: ...
    def promote_task(
        self, task_id: str, *, actor: str, reason: Optional[str] = None, dry_run: bool = False
    ) -> tuple[bool, Optional[str]]: ...
    def reassign_task(
        self, task_id: str, profile: Optional[str], *, reclaim_first: bool = False, reason: Optional[str] = None
    ) -> bool: ...
    def reclaim_task(self, task_id: str, *, reason: Optional[str] = None, signal_fn=None) -> bool: ...
    def recompute_ready(self, failure_limit: int | None = None) -> int: ...
    def reopen_review_task(self, task_id: str) -> bool: ...
    def request_changes(
        self, task_id: str, *, reason: str, expected_run_id: Optional[int] = None
    ) -> tuple[bool, Optional[str]]: ...
    def request_review(
        self,
        task_id: str,
        *,
        summary: Optional[str] = None,
        metadata: Optional[dict] = None,
        reviewer: Optional[str] = None,
        expected_run_id: Optional[int] = None,
        force: bool = False,
        with_reason: bool = False,
    ) -> Any: ...
    def schedule_task(
        self, task_id: str, *, reason: Optional[str] = None, expected_run_id: Optional[int] = None
    ) -> bool: ...
    def set_model_override(self, task_id: str, model: Optional[str], provider: Optional[str] = None) -> bool: ...
    def set_reasoning_effort(self, task_id: str, effort: Optional[str]) -> bool: ...
    def specify_triage_task(
        self,
        task_id: str,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        assignee: Optional[str] = None,
        author: Optional[str] = None,
    ) -> bool: ...
    def store_attachment_bytes(
        self,
        task_id: str,
        filename: str,
        data: bytes,
        *,
        content_type: Optional[str] = None,
        uploaded_by: Optional[str] = None,
        board: Optional[str] = None,
        max_bytes: Optional[int] = None,
    ) -> int: ...
    def task_graph_context(self, task_id: str) -> dict: ...
    def task_graph_contexts(self, task_ids: Iterable[str]) -> dict[str, dict]: ...
    def unblock_task(self, task_id: str) -> bool: ...
    def unlink_tasks(self, parent_id: str, child_id: str) -> bool: ...
    def unsatisfied_parents(self, task_id: str) -> list[tuple[str, str]]: ...

    def _record_task_failure(
        self,
        task_id: str,
        error: str,
        *,
        outcome: str,
        failure_limit: int | None = None,
        force_trip: bool = False,
        release_claim: bool = False,
        end_run: bool = False,
        event_payload_extra: Optional[dict] = None,
        infrastructure: bool = False,
    ) -> bool: ...
    def adopt_worker_pid(self, task_id: str, run_id: int, pid: int) -> bool: ...
    def dispatch_once(
        self,
        *,
        spawn_fn=None,
        ttl_seconds: Optional[int] = None,
        dry_run: bool = False,
        max_spawn: Optional[int] = None,
        max_in_progress: Optional[int] = None,
        failure_limit: int = DEFAULT_FAILURE_LIMIT,
        stale_timeout_seconds: int = 0,
        board: Optional[str] = None,
        default_assignee: Optional[str] = None,
        max_in_progress_per_profile: Optional[int] = None,
        reconcile_orphans: bool = True,
    ) -> DispatchResult: ...
    def has_spawnable_ready(self) -> bool: ...
    def has_spawnable_review(self) -> bool: ...
    def heartbeat_worker(
        self, task_id: str, *, note: Optional[str] = None, expected_run_id: Optional[int] = None
    ) -> bool: ...

    def add_notify_sub(
        self,
        *,
        task_id: str,
        platform: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        user_id_alt: Optional[str] = None,
        chat_type: Optional[str] = None,
        notifier_profile: Optional[str] = None,
        delivery_mode: Optional[str] = None,
        delivery_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None: ...
    def advance_notify_cursor(
        self, *, task_id: str, platform: str, chat_id: str, thread_id: Optional[str] = None, new_cursor: int
    ) -> None: ...
    def claim_unseen_events_for_sub(
        self,
        *,
        task_id: str,
        platform: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        kinds: Optional[Iterable[str]] = None,
    ) -> tuple[int, int, list[Event]]: ...
    def list_notify_subs(
        self,
        task_id: Optional[str] = None,
        *,
        notifier_profiles: Optional[Iterable[str]] = None,
        include_unowned: bool = False,
    ) -> list[dict]: ...
    def purge_stale_done_notify_subs(self, *, max_age_days: int = 30) -> int: ...
    def record_notify_ping(
        self, *, task_id: str, platform: str, chat_id: str, thread_id: Optional[str] = None, event_id: int
    ) -> None: ...
    def remove_notify_sub(
        self, *, task_id: str, platform: str, chat_id: str, thread_id: Optional[str] = None
    ) -> bool: ...
    def retarget_notify_subs(self, *, platform: str, from_chat_ids: Iterable[str], to_chat_id: str) -> int: ...
    def rewind_notify_cursor(
        self,
        *,
        task_id: str,
        platform: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        claimed_cursor: int,
        old_cursor: int,
    ) -> bool: ...

    def _defer_shared_workspace_cleanup(self, task_id: str, path: Path | str) -> bool: ...
    def _defer_shared_worktree_cleanup(self, task_id: str, path: Path | str) -> bool: ...
    def set_workspace_path(self, task_id: str, path: Path | str) -> None: ...

    def create_swarm(
        self,
        *,
        goal: str,
        workers: Iterable[SwarmWorkerSpec],
        verifier_assignee: str,
        synthesizer_assignee: str,
        root_title: Optional[str] = None,
        verifier_title: str = "Verify swarm outputs",
        synthesizer_title: str = "Synthesize swarm outputs",
        tenant: Optional[str] = None,
        created_by: str = "swarm-orchestrator",
        workspace_kind: Optional[str] = None,
        workspace_path: Optional[str] = None,
        priority: int = 0,
        idempotency_key: Optional[str] = None,
    ) -> SwarmCreated: ...
    def latest_blackboard(self, root_id: str) -> dict[str, Any]: ...
    def post_blackboard_update(self, root_id: str, *, author: str, key: str, value: Any) -> int: ...

    def decompose_triage_task(
        self,
        task_id: str,
        *,
        root_assignee: Optional[str],
        children: list[dict],
        author: Optional[str] = None,
        auto_promote: bool = True,
    ) -> Optional[list[str]]: ...

    def claimed_task(self, task_id: str, run_id: int, claim_lock: str) -> Task | None: ...
    def owner_admission(self, task_id: str, run_id: int) -> dict[str, Any] | None: ...
    def review_attempt(self, task_id: str, run_id: int) -> bool: ...
    def admit_claim(
        self,
        task_id: str,
        run_id: int,
        claim_lock: str,
        *,
        owner_db: str,
        session_id: str,
        request_id: str,
        pid: int,
    ) -> bool: ...
    def bind_worker(
        self, task_id: str, run_id: int, claim_lock: str, *, pid: int, fingerprint: str | int
    ) -> tuple[bool, int | None]: ...
    def submitter_identity(self, run_id: int) -> tuple[int | None, str | int | None] | None: ...
    def worker_matches(self, task_id: str, run_id: int, claim_lock: str, pid: int) -> bool: ...
    def record_worker_result(
        self, task_id: str, run_id: int, claim_lock: str, *, pid: int, exit_code: int, last_output: str
    ) -> None: ...
    def record_worker_loss(
        self, task_id: str, run_id: int, claim_lock: str, *, reason: str, pid: int | None, bound: bool
    ) -> None: ...
    def worker_result(self, task_id: str, run_id: int, claim_lock: str) -> dict[str, Any]: ...
    def claim_is_live(
        self, task_id: str, run_id: str, claim_lock: str, *, now: int, expected_pid: int | None
    ) -> bool: ...

    def diagnostic_inputs(
        self, task_ids: list[str] | None = None
    ) -> list[tuple[dict, list[dict], list[dict], dict | None]]: ...
    def task_labels(self, task_ids: list[str]) -> dict[str, dict]: ...
    def board_rollups(self) -> tuple[dict[str, dict[str, int]], dict[str, int], dict[str, dict[str, int]]]: ...
    def tenants(self) -> list[str]: ...
    def parents_blocking_ready(self, task_id: str) -> list[dict]: ...
    def active_workers(self) -> list[dict]: ...
    def status_counts(self) -> dict[str, int]: ...
    def event_cursor(self) -> int: ...
    def events_after(self, cursor: int) -> tuple[int, list[dict]]: ...
    def watch_events_after(self, cursor: int) -> list[dict]: ...
    def archived_workspaces(self) -> list[dict]: ...
    def edit_task_text(
        self, task_id: str, *, title: str | None, body: str | None, board: str | None = None
    ) -> None: ...
    def move_task_status(self, task_id: str, new_status: str) -> bool: ...


class KanbanStore(Protocol):
    def open_board(
        self, db_path: Path | None = None, *, board: str | None = None, read_only: bool = False
    ) -> KanbanBoard: ...
    def first_board_with_work(self, statuses: tuple[str, ...]) -> str | None: ...
    def worker_result_timeout(self) -> float: ...

    def _host_prefix(self) -> str: ...
    def attachments_root(self, board: Optional[str] = None) -> Path: ...
    def board_exists(self, board: Optional[str] = None) -> bool: ...
    def gc_worker_logs(self, *, older_than_seconds: int = 30 * 24 * 3600, board: Optional[str] = None) -> int: ...
    def get_current_board(self) -> str: ...
    def kanban_db_path(self, board: Optional[str] = None) -> Path: ...
    def kanban_home(self) -> Path: ...
    def list_profiles_on_disk(self) -> list[str]: ...
    def pin_first_board_resolution(self) -> AbstractContextManager[None]: ...
    def read_worker_log(
        self, task_id: str, *, tail_bytes: Optional[int] = None, board: Optional[str] = None
    ) -> Optional[str]: ...
    def scoped_current_board(self, slug: str) -> AbstractContextManager[None]: ...
    def set_current_board(self, slug: str) -> Path: ...
    def task_attachments_dir(self, task_id: str, board: Optional[str] = None) -> Path: ...
    def worker_log_path(self, task_id: str, *, board: Optional[str] = None) -> Path: ...
    def workspaces_root(self, board: Optional[str] = None) -> Path: ...

    def create_board(
        self,
        slug: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        icon: Optional[str] = None,
        color: Optional[str] = None,
        default_workdir: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> dict: ...
    def list_boards(self, *, include_archived: bool = True) -> list[dict]: ...
    def read_board_metadata(self, board: Optional[str] = None) -> dict: ...
    def remove_board(self, slug: str, *, archive: bool = True) -> dict: ...
    def write_board_metadata(
        self,
        board: Optional[str],
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        icon: Optional[str] = None,
        color: Optional[str] = None,
        archived: Optional[bool] = None,
        default_workdir: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> dict: ...

    def init_db(self, db_path: Optional[Path] = None, *, board: Optional[str] = None) -> Path: ...
    def repair_db(self, db_path: Optional[Path] = None, *, board: Optional[str] = None) -> RepairResult: ...

    def _process_fingerprint(self, pid: int) -> Optional[str]: ...
    def _worker_alive(self, pid: Optional[int], started_at) -> bool: ...
    def _worker_profile_scope(self, hermes_home: str) -> Any: ...
    def _worker_terminal_timeout_env(
        self, max_runtime_seconds: Optional[int], current_timeout: Optional[str]
    ) -> Optional[str]: ...
    def dispatch_profile_allowlist_summary(self) -> str: ...
    def _dispatch_profile_allowlist(self, normalize_profile_name: Callable[[str], str]) -> frozenset[str] | None: ...
    def _profile_exists_fn(self) -> Callable[[str], bool] | None: ...
    def review_dispatch_enabled(self) -> bool: ...
    def reap_worker_zombies(self) -> list[int]: ...
    def resolve_max_in_progress(self, configured: Optional[int]) -> Optional[int]: ...
    def run_daemon(
        self,
        *,
        interval: float = 60.0,
        max_spawn: Optional[int] = None,
        failure_limit: int = DEFAULT_FAILURE_LIMIT,
        stop_event=None,
        on_tick=None,
    ) -> None: ...

    def count_notify_subs(
        self,
        db_path: Optional[Path] = None,
        *,
        board: Optional[str] = None,
        notifier_profiles: Optional[Iterable[str]] = None,
        include_unowned: bool = False,
        platform: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> int: ...

    def _cleanup_worktree_workspace(self, task_id: str, path: str, branch_name: Optional[str] = None) -> None: ...
    def _git_toplevel(self, path: Path) -> Optional[Path]: ...
    def _is_managed_scratch_path(self, p: Path) -> bool: ...
    def resolve_workspace(self, task: Task, *, board: Optional[str] = None) -> Path: ...

    def export_board(
        self,
        board: Optional[str],
        output_path: str,
        *,
        include_attachments: bool = True,
        include_logs: bool = False,
    ) -> dict[str, Any]: ...
    def import_board(
        self, archive_path: str, slug: Optional[str] = None, *, activate: bool = False
    ) -> dict[str, Any]: ...
