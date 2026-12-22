"""Debug-only instrumentation of synchronous repository operations."""

from collections.abc import Callable

from ._holder import StoreHolder


def set_storage_observer(observer: Callable[[str], None] | None) -> None:
    if observer is None:
        if getattr(StoreHolder, '_loop_guard_installed', False):
            StoreHolder._read_ctx = StoreHolder._read_ctx.__wrapped__
            StoreHolder._execute_write = StoreHolder._execute_write.__wrapped__
            StoreHolder._loop_guard_installed = False
        return
    if not getattr(StoreHolder, '_loop_guard_installed', False):
        read, write = StoreHolder._read_ctx, StoreHolder._execute_write

        def _read_ctx(self, *args, **kwargs):
            observer('read')
            return read(self, *args, **kwargs)

        def _execute_write(self, *args, **kwargs):
            observer('write')
            return write(self, *args, **kwargs)
        _read_ctx.__wrapped__, _execute_write.__wrapped__ = read, write
        StoreHolder._read_ctx, StoreHolder._execute_write = _read_ctx, _execute_write
        StoreHolder._loop_guard_installed = True
