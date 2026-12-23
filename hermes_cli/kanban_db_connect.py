"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban.types import (
    KanbanDbCorruptError,
    RepairResult,
)
from persistence.kanban import KanbanStore
from persistence.kanban.facade import store_operation

init_db = store_operation(KanbanStore.init_db)
repair_db = store_operation(KanbanStore.repair_db)
from persistence.kanban.facade import connect, connect_closing
