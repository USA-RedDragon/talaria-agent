"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban import KanbanBoard
from persistence.kanban.facade import board_operation

decompose_triage_task = board_operation(KanbanBoard.decompose_triage_task)
