"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban import KanbanStore
from persistence.kanban.facade import store_operation

create_board = store_operation(KanbanStore.create_board)
list_boards = store_operation(KanbanStore.list_boards)
read_board_metadata = store_operation(KanbanStore.read_board_metadata)
remove_board = store_operation(KanbanStore.remove_board)
write_board_metadata = store_operation(KanbanStore.write_board_metadata)
