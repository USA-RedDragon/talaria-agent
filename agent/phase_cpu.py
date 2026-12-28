import gc
from functools import wraps
from threading import RLock, local
from time import monotonic_ns, thread_time_ns
from types import coroutine
from weakref import ref

_ENABLED = True
_LOCAL = local()
_REGISTRY_LOCK = RLock()
_LIVE = {}
_RETIRED = {}
_ZERO = (0, 0, 0)
_GC_NAMES = ("gc.gen0", "gc.gen1", "gc.gen2")
_GC_TOTALS = {}
_gc_start = None


def _merge(target, source):
    for name, (cpu, wall, count) in source.items():
        old_cpu, old_wall, old_count = target.get(name, _ZERO)
        target[name] = old_cpu + cpu, old_wall + wall, old_count + count


class _ThreadCounters:
    __slots__ = ("current", "loop", "loop_cpu", "loop_wall", "totals")

    def __init__(self):
        self.current = None
        self.totals = {}
        self.loop = None


class _ThreadRetirement:
    __slots__ = ("key",)

    def __init__(self, totals):
        self.key = id(totals)
        with _REGISTRY_LOCK:
            _LIVE[self.key] = totals

    def __del__(self):
        with _REGISTRY_LOCK:
            totals = _LIVE.pop(self.key, None)
            if totals:
                _merge(_RETIRED, totals)


def _thread_counters():
    state = _ThreadCounters()
    _LOCAL.retirement = _ThreadRetirement(state.totals)
    _LOCAL.state = state
    return state


def _record(totals, name, cpu, wall):
    old_cpu, old_wall, count = totals.get(name, _ZERO)
    totals[name] = old_cpu + cpu, old_wall + wall, count + 1


def _gc_timing(event, info):
    """Collections are serialized. Never take a lock or touch thread registration here."""
    global _gc_start
    if event == "start":
        _gc_start = monotonic_ns(), thread_time_ns()
    elif event == "stop" and _gc_start is not None:
        wall, cpu = _gc_start
        _gc_start = None
        generation = info["generation"]
        if 0 <= generation < len(_GC_NAMES):
            _record(_GC_TOTALS, _GC_NAMES[generation], thread_time_ns() - cpu, monotonic_ns() - wall)


def install_gc_timing():
    with _REGISTRY_LOCK:
        if _ENABLED and _gc_timing not in gc.callbacks:
            gc.callbacks.append(_gc_timing)


class _Span:
    __slots__ = (
        "child_cpu",
        "child_wall",
        "deferred",
        "name",
        "parent",
        "start_cpu",
        "start_wall",
        "state",
        "total_child_wall",
        "total_cpu",
    )

    def __init__(self, name, deferred=False):
        self.name = name
        self.deferred = deferred
        if deferred:
            self.total_cpu = self.total_child_wall = 0

    def __enter__(self):
        try:
            state = _LOCAL.state
        except AttributeError:
            state = _thread_counters()
        self.state = state
        self.parent = state.current
        state.current = self
        self.child_cpu = self.child_wall = 0
        self.start_wall = monotonic_ns()
        self.start_cpu = thread_time_ns()
        return self

    def __exit__(self, *_exc):
        cpu = thread_time_ns() - self.start_cpu
        wall = monotonic_ns() - self.start_wall
        parent = self.parent
        self.state.current = parent
        if parent is not None:
            parent.child_cpu += cpu
            parent.child_wall += wall
        elif self.state.loop is not None:
            self.state.loop_cpu += cpu
            self.state.loop_wall += wall
        cpu -= self.child_cpu
        if self.deferred:
            self.total_cpu += cpu
            self.total_child_wall += self.child_wall
        else:
            self._publish(cpu, wall - self.child_wall)

    def _publish(self, cpu, wall):
        _record(self.state.totals, self.name, cpu, wall)


class _TurnSpan(_Span):
    """Split exclusive time at loop boundaries, publishing only when the whole turn closes."""

    __slots__ = ("last_cpu", "last_wall", "parts", "stage")

    def __init__(self, name):
        super().__init__(name)
        self.parts = {}
        self.stage = "turn.other.setup"
        self.last_cpu = self.last_wall = 0

    def split(self, cpu, wall):
        _record(self.parts, self.stage, cpu - self.last_cpu, wall - self.last_wall)
        self.last_cpu, self.last_wall = cpu, wall

    def _publish(self, cpu, wall):
        self.split(cpu, wall)
        with _REGISTRY_LOCK:
            super()._publish(cpu, wall)
            _merge(self.state.totals, self.parts)


def turn_stage(name):
    """Begin a fixed-label slice of the current turn, excluding nested phases."""
    state = getattr(_LOCAL, "state", None)
    if state is not None and isinstance(span := state.current, _TurnSpan):
        span.split(thread_time_ns() - span.start_cpu - span.child_cpu,
                   monotonic_ns() - span.start_wall - span.child_wall)
        span.stage = name


class _Disabled:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass


_DISABLED = _Disabled()


def enabled():
    return _ENABLED


def phase(name):
    """Measure a synchronous scope; name must be a fixed, content-free label."""
    return _Span(name) if _ENABLED else _DISABLED


def phase_function(name):
    """Measure a synchronous function using the same exclusive scope semantics."""

    def decorate(func):
        if not _ENABLED:
            return func

        span_type = _TurnSpan if name == "turn.other" else _Span

        @wraps(func)
        def wrapped(*args, **kwargs):
            with span_type(name):
                return func(*args, **kwargs)

        return wrapped

    return decorate


@coroutine
def _step_awaitable(awaitable, span):
    iterator = awaitable.__await__()
    try:
        with span:
            yielded = next(iterator)
        while True:
            try:
                sent = yield yielded
            except GeneratorExit:
                if (close := getattr(iterator, "close", None)) is not None:
                    with span:
                        close()
                raise
            except BaseException as exc:
                if (throw := getattr(iterator, "throw", None)) is None:
                    raise
                with span:
                    yielded = throw(exc)
            else:
                with span:
                    yielded = next(iterator) if sent is None else iterator.send(sent)
    except StopIteration as done:
        return done.value


async def async_phase(name, awaitable):
    """Record wall latency once and charge CPU only while this awaitable runs."""
    if not _ENABLED:
        return await awaitable
    start_wall = monotonic_ns()
    span = _Span(name, deferred=True)
    try:
        return await _step_awaitable(awaitable, span)
    finally:
        state = getattr(_LOCAL, "state", None) or _thread_counters()
        wall = monotonic_ns() - start_wall - span.total_child_wall
        _record(state.totals, name, span.total_cpu, wall)


async def phase_steps(name, awaitable):
    """Charge each active step of a long-lived socket immediately, including cancellation."""
    if not _ENABLED:
        return await awaitable
    return await _step_awaitable(awaitable, _Span(name))


def loop_checkpoint(loop):
    """Charge loop-thread gaps between root scopes, never their nested work or other threads.

    Called on the owner thread by existing timers. The baseline advances by each
    outermost synchronous slice, even if its async operation has not completed.
    """
    if not _ENABLED:
        return
    state = getattr(_LOCAL, "state", None) or _thread_counters()
    if state.current is not None:
        state.loop = None
        return
    now = thread_time_ns()
    wall = monotonic_ns()
    if state.loop is not None and state.loop() is loop:
        _record(state.totals, "gateway.loop.between_phases", now - state.loop_cpu, wall - state.loop_wall)
    else:
        state.loop = ref(loop)
    state.loop_cpu = now
    state.loop_wall = wall


def snapshot():
    """Return cumulative completed phase totals, including threads that exited."""
    with _REGISTRY_LOCK:
        retired = _RETIRED.copy()
        live = tuple(totals.copy() for totals in _LIVE.values())
    for totals in live:
        _merge(retired, totals)
    retired.update(_GC_TOTALS.copy())
    return {
        name: {"cpu_ns": cpu, "wall_ns": wall, "count": count}
        for name, (cpu, wall, count) in retired.items()
    }
