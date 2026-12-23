"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban import KanbanStore
from persistence.kanban.facade import store_operation

export_board = store_operation(KanbanStore.export_board)
import_board = store_operation(KanbanStore.import_board)
