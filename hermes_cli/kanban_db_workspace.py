"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban import KanbanBoard, KanbanStore
from persistence.kanban.facade import board_operation, store_operation

_defer_shared_workspace_cleanup = board_operation(KanbanBoard._defer_shared_workspace_cleanup)
_defer_shared_worktree_cleanup = board_operation(KanbanBoard._defer_shared_worktree_cleanup)
set_workspace_path = board_operation(KanbanBoard.set_workspace_path)
_cleanup_worktree_workspace = store_operation(KanbanStore._cleanup_worktree_workspace)
_git_toplevel = store_operation(KanbanStore._git_toplevel)
_is_managed_scratch_path = store_operation(KanbanStore._is_managed_scratch_path)
resolve_workspace = store_operation(KanbanStore.resolve_workspace)
