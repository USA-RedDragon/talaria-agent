"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban.types import (
    _NOTIFY_DELIVERY_MODES,
)
from persistence.kanban import KanbanBoard, KanbanStore
from persistence.kanban.facade import board_operation, store_operation

add_notify_sub = board_operation(KanbanBoard.add_notify_sub)
advance_notify_cursor = board_operation(KanbanBoard.advance_notify_cursor)
claim_unseen_events_for_sub = board_operation(KanbanBoard.claim_unseen_events_for_sub)
list_notify_subs = board_operation(KanbanBoard.list_notify_subs)
purge_stale_done_notify_subs = board_operation(KanbanBoard.purge_stale_done_notify_subs)
record_notify_ping = board_operation(KanbanBoard.record_notify_ping)
remove_notify_sub = board_operation(KanbanBoard.remove_notify_sub)
retarget_notify_subs = board_operation(KanbanBoard.retarget_notify_subs)
rewind_notify_cursor = board_operation(KanbanBoard.rewind_notify_cursor)
count_notify_subs = store_operation(KanbanStore.count_notify_subs)
