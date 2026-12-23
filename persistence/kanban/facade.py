"""CLI compatibility helpers for typed Kanban operations."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from functools import wraps
from pathlib import Path
from typing import Callable, Concatenate, Iterator, ParamSpec, TypeVar

from . import KanbanBoard, KanbanStore
from persistence_assembly import kanban_store

_P = ParamSpec("_P")
_T = TypeVar("_T")


def board_operation(
    method: Callable[Concatenate[KanbanBoard, _P], _T],
) -> Callable[Concatenate[KanbanBoard, _P], _T]:
    @wraps(method)
    def invoke(conn: KanbanBoard, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        return getattr(conn, method.__name__)(*args, **kwargs)

    return invoke


def store_operation(method: Callable[Concatenate[KanbanStore, _P], _T]) -> Callable[_P, _T]:
    @wraps(method)
    def invoke(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        return getattr(kanban_store(), method.__name__)(*args, **kwargs)

    return invoke


def connect(db_path: Path | None = None, *, board: str | None = None) -> KanbanBoard:
    return kanban_store().open_board(db_path, board=board)


@contextmanager
def connect_closing(db_path: Path | None = None, *, board: str | None = None) -> Iterator[KanbanBoard]:
    handle = connect(db_path, board=board)
    try:
        yield handle
    finally:
        with suppress(Exception):
            handle.close()
