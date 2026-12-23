"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban.types import (
    DEFAULT_FAILURE_LIMIT,
    DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
    UNVERIFIED_WORKER_FINGERPRINT,
    DispatchResult,
    describe_suppression,
    _positive_int,
)
from persistence.kanban import KanbanBoard, KanbanStore
from persistence.kanban.facade import board_operation, store_operation

_record_task_failure = board_operation(KanbanBoard._record_task_failure)
adopt_worker_pid = board_operation(KanbanBoard.adopt_worker_pid)
dispatch_once = board_operation(KanbanBoard.dispatch_once)
has_spawnable_ready = board_operation(KanbanBoard.has_spawnable_ready)
has_spawnable_review = board_operation(KanbanBoard.has_spawnable_review)
heartbeat_worker = board_operation(KanbanBoard.heartbeat_worker)
_process_fingerprint = store_operation(KanbanStore._process_fingerprint)
_worker_alive = store_operation(KanbanStore._worker_alive)
_worker_profile_scope = store_operation(KanbanStore._worker_profile_scope)
_worker_terminal_timeout_env = store_operation(KanbanStore._worker_terminal_timeout_env)
dispatch_profile_allowlist_summary = store_operation(KanbanStore.dispatch_profile_allowlist_summary)
_dispatch_profile_allowlist = store_operation(KanbanStore._dispatch_profile_allowlist)
_profile_exists_fn = store_operation(KanbanStore._profile_exists_fn)
review_dispatch_enabled = store_operation(KanbanStore.review_dispatch_enabled)
reap_worker_zombies = store_operation(KanbanStore.reap_worker_zombies)
resolve_max_in_progress = store_operation(KanbanStore.resolve_max_in_progress)
run_daemon = store_operation(KanbanStore.run_daemon)
