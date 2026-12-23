"""Kanban application entry points backed by domain capabilities."""

from hermes_cli.kanban_workflow import DEFAULT_STATUSES as VALID_STATUSES
from persistence_assembly import kanban_store
from persistence.kanban.types import (
    VALID_INITIAL_STATUSES,
    TASK_SORT_ORDERS,
    VALID_BLOCK_KINDS,
    KANBAN_ATTACHMENT_MAX_BYTES,
    DEFAULT_CLAIM_TTL_SECONDS,
    DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS,
    KANBAN_RATE_LIMIT_EXIT_CODE,
    KANBAN_TERMINAL_PROVIDER_EXIT_CODE,
    DEFAULT_BOARD,
    _normalize_board_slug,
    _require_slug,
    Task,
    Run,
    Comment,
    Attachment,
    Event,
    _to_epoch,
    AttachmentTooLarge,
    _safe_attachment_name,
    _collision_free_path,
    HallucinatedCardsError,
    EmptyCompletionError,
    ArtifactPreservationError,
    LiveClaimError,
    redact_review_value,
    task_age,
    DEFAULT_FAILURE_LIMIT,
    DispatchResult,
)
from persistence.kanban import KanbanBoard, KanbanStore
from persistence.kanban.facade import board_operation, store_operation

add_attachment = board_operation(KanbanBoard.add_attachment)
add_comment = board_operation(KanbanBoard.add_comment)
archive_task = board_operation(KanbanBoard.archive_task)
assign_task = board_operation(KanbanBoard.assign_task)
block_task = board_operation(KanbanBoard.block_task)
board_stats = board_operation(KanbanBoard.board_stats)
build_worker_context = board_operation(KanbanBoard.build_worker_context)
child_ids = board_operation(KanbanBoard.child_ids)
claim_task = board_operation(KanbanBoard.claim_task)
complete_task = board_operation(KanbanBoard.complete_task)
create_task = board_operation(KanbanBoard.create_task)
current_run_started_ats = board_operation(KanbanBoard.current_run_started_ats)
delete_archived_task = board_operation(KanbanBoard.delete_archived_task)
delete_attachment = board_operation(KanbanBoard.delete_attachment)
delete_task = board_operation(KanbanBoard.delete_task)
edit_task = board_operation(KanbanBoard.edit_task)
gc_events = board_operation(KanbanBoard.gc_events)
get_attachment = board_operation(KanbanBoard.get_attachment)
get_run = board_operation(KanbanBoard.get_run)
get_task = board_operation(KanbanBoard.get_task)
goal_run_status = board_operation(KanbanBoard.goal_run_status)
heartbeat_claim = board_operation(KanbanBoard.heartbeat_claim)
known_assignees = board_operation(KanbanBoard.known_assignees)
latest_run = board_operation(KanbanBoard.latest_run)
latest_summaries = board_operation(KanbanBoard.latest_summaries)
latest_summary = board_operation(KanbanBoard.latest_summary)
link_tasks = board_operation(KanbanBoard.link_tasks)
list_attachments = board_operation(KanbanBoard.list_attachments)
list_comments = board_operation(KanbanBoard.list_comments)
list_comments_after = board_operation(KanbanBoard.list_comments_after)
list_events = board_operation(KanbanBoard.list_events)
list_runs = board_operation(KanbanBoard.list_runs)
list_tasks = board_operation(KanbanBoard.list_tasks)
notify_task_updated = board_operation(KanbanBoard.notify_task_updated)
parent_ids = board_operation(KanbanBoard.parent_ids)
promote_task = board_operation(KanbanBoard.promote_task)
reassign_task = board_operation(KanbanBoard.reassign_task)
reclaim_task = board_operation(KanbanBoard.reclaim_task)
recompute_ready = board_operation(KanbanBoard.recompute_ready)
reopen_review_task = board_operation(KanbanBoard.reopen_review_task)
request_changes = board_operation(KanbanBoard.request_changes)
request_review = board_operation(KanbanBoard.request_review)
schedule_task = board_operation(KanbanBoard.schedule_task)
set_model_override = board_operation(KanbanBoard.set_model_override)
set_reasoning_effort = board_operation(KanbanBoard.set_reasoning_effort)
specify_triage_task = board_operation(KanbanBoard.specify_triage_task)
store_attachment_bytes = board_operation(KanbanBoard.store_attachment_bytes)
task_graph_context = board_operation(KanbanBoard.task_graph_context)
task_graph_contexts = board_operation(KanbanBoard.task_graph_contexts)
unblock_task = board_operation(KanbanBoard.unblock_task)
unlink_tasks = board_operation(KanbanBoard.unlink_tasks)
unsatisfied_parents = board_operation(KanbanBoard.unsatisfied_parents)
_host_prefix = store_operation(KanbanStore._host_prefix)
attachments_root = store_operation(KanbanStore.attachments_root)
board_exists = store_operation(KanbanStore.board_exists)
create_board = store_operation(KanbanStore.create_board)
gc_worker_logs = store_operation(KanbanStore.gc_worker_logs)
get_current_board = store_operation(KanbanStore.get_current_board)
init_db = store_operation(KanbanStore.init_db)
kanban_db_path = store_operation(KanbanStore.kanban_db_path)
kanban_home = store_operation(KanbanStore.kanban_home)
list_boards = store_operation(KanbanStore.list_boards)
list_profiles_on_disk = store_operation(KanbanStore.list_profiles_on_disk)
pin_first_board_resolution = store_operation(KanbanStore.pin_first_board_resolution)
read_board_metadata = store_operation(KanbanStore.read_board_metadata)
read_worker_log = store_operation(KanbanStore.read_worker_log)
remove_board = store_operation(KanbanStore.remove_board)
scoped_current_board = store_operation(KanbanStore.scoped_current_board)
set_current_board = store_operation(KanbanStore.set_current_board)
task_attachments_dir = store_operation(KanbanStore.task_attachments_dir)
worker_log_path = store_operation(KanbanStore.worker_log_path)
workspaces_root = store_operation(KanbanStore.workspaces_root)
write_board_metadata = store_operation(KanbanStore.write_board_metadata)
