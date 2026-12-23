"""Kanban application entry points backed by domain capabilities."""

from persistence.kanban.types import (
    BLACKBOARD_PREFIX,
    SwarmWorkerSpec,
    SwarmCreated,
    parse_worker_arg,
)
from persistence.kanban import KanbanBoard
from persistence.kanban.facade import board_operation

create_swarm = board_operation(KanbanBoard.create_swarm)
latest_blackboard = board_operation(KanbanBoard.latest_blackboard)
post_blackboard_update = board_operation(KanbanBoard.post_blackboard_update)
