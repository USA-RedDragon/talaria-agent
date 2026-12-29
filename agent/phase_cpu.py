import gc
import sys
import time
from contextlib import ExitStack, contextmanager
from contextvars import Context
from functools import partial, wraps
from threading import RLock, current_thread, enumerate as threads, get_native_id, local, main_thread
from time import monotonic_ns, thread_time_ns
from types import BuiltinMethodType, FunctionType, MethodType, coroutine
from weakref import ref

_ENABLED = True
_LOCAL = local()
_REGISTRY_LOCK = RLock()
_LIVE = {}
_RETIRED = {}
_SAMPLED_CPU = "_talaria_sampled_cpu_ns"
_ZERO = (0, 0, 0)
_GC_NAMES = ("gc.gen0", "gc.gen1", "gc.gen2")
_GC_TOTALS = {}
_gc_start = None


def _merge(target, source):
    for name, (cpu, wall, count) in source.items():
        old_cpu, old_wall, old_count = target.get(name, _ZERO)
        target[name] = old_cpu + cpu, old_wall + wall, old_count + count


def native_cpu_ns(tid):
    """Linux MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED), without dereferencing pthread_t."""
    if sys.platform == "linux" and tid:
        try:
            return time.clock_gettime_ns((~tid << 3) | 6)
        except (OSError, ValueError, OverflowError):
            return None
    return None


_CALLABLE_LABELS = set()


def callable_phase(prefix, fn, args=()):
    """Bound code identities only; never inspect arguments as text or call user descriptors."""
    for _ in range(6):
        kind = type(fn)
        if kind is partial:
            fn, args = fn.func, fn.args
        elif kind is BuiltinMethodType and type(fn.__self__) is Context and fn.__name__ == 'run':
            if type(args) not in (tuple, list) or not args:
                break
            fn, args = args[0], ()
        elif kind is MethodType:
            fn = fn.__func__
        elif kind is FunctionType:
            if '__wrapped__' in fn.__dict__:
                fn = fn.__wrapped__
                continue
            code = fn.__code__
            name = code.co_qualname
            if len(name) > 160 or code.co_filename.startswith('<'):
                break
            name = name.replace('.<locals>.', '.').replace('<lambda>', 'lambda')
            if not name.isascii() or not all(part.isidentifier() for part in name.split('.')):
                break
            label = f'{prefix}.{name}'
            with _REGISTRY_LOCK:
                if len(_CALLABLE_LABELS) >= 128 and label not in _CALLABLE_LABELS:
                    break
                _CALLABLE_LABELS.add(label)
            return label
        else:
            break
    return prefix


def _worker_label(thread):
    if thread is main_thread():
        return None
    for prefix, group in (
        ("ThreadPoolExecutor-", "pool"), ("asyncio_", "asyncio"), ("AnyIO worker", "anyio"),
        ("compaction-digest", "digest"), ("compress-ctx-timeout", "compression"),
        ("async-delegate", "delegate"), ("tui-rpc", "tui"), ("device-pipe", "device_pipe"),
        ("hermes-protected-aux", "aux"), ("rule-extractor-", "rules"), ("proc-poller", "poller"),
        ("tool-call", "tool"), ("deadline-", "deadline"), ("hermes-gateway", "turn"),
    ):
        if thread.name.startswith(prefix):
            return f"gateway.worker.{group}.unscoped"
    if thread.name.startswith("Thread-"):
        for suffix, group in (("(serve_forever)", "server"), ("(<lambda>)", "lambda"),
                              ("(_monitor)", "monitor"), ("(_run)", "runner"), ("(_reader)", "reader")):
            if thread.name.endswith(suffix):
                return f"gateway.worker.{group}.unscoped"
    attrs = vars(thread)
    target = attrs.get('_target')
    if target is None:
        target = vars(type(thread)).get('run')
    return callable_phase('gateway.worker.other.unscoped', target, attrs.get('_args', ()))


def sample_unscoped_workers(workers, clocks=None, seen=None):
    """Credit Linux scheduler clocks only until the thread takes over its own accounting."""
    if not _ENABLED:
        return
    with _REGISTRY_LOCK:
        for thread in workers:
            if (seen is not None and thread.ident not in seen) or thread is main_thread():
                continue
            attrs = vars(thread)
            previous = attrs.get(_SAMPLED_CPU, 0)
            if previous is None:
                continue
            now = native_cpu_ns(thread.native_id) if clocks is None else round(clocks[thread.ident] * 1e9)
            if now is not None and now > previous and thread.is_alive():
                attrs[_SAMPLED_CPU] = now
                _record(_RETIRED, _worker_label(thread), now - previous, 0)


class _ThreadCounters:
    __slots__ = ("current", "last_cpu", "lock", "loop", "loop_cpu", "loop_wall", "published", "tid", "totals", "worker")

    def __init__(self):
        self.tid = get_native_id()
        self.current = None
        self.totals = {}
        self.published = None
        self.lock = RLock()
        self.loop = None
        self.worker = _worker_label(current_thread())
        self.last_cpu = 0

    def gap(self, now):
        _record(self.totals, self.worker, now - self.last_cpu, 0)
        self.last_cpu = now


class _ThreadRetirement:
    __slots__ = ("state",)

    def __init__(self, state):
        self.state = state
        thread = current_thread()
        with _REGISTRY_LOCK:
            state.last_cpu = vars(thread).get(_SAMPLED_CPU) or 0
            vars(thread)[_SAMPLED_CPU] = None
            _LIVE[state] = state.totals

    def __del__(self):
        state = self.state
        with _REGISTRY_LOCK, state.lock:
            if state.worker and state.current is None and get_native_id() == state.tid:
                state.gap(thread_time_ns())
            totals = _LIVE.pop(state, None)
            if totals:
                _merge(_RETIRED, totals)


def _thread_counters():
    state = _ThreadCounters()
    _LOCAL.retirement = _ThreadRetirement(state)
    _LOCAL.state = state
    return state


def _record(totals, name, cpu, wall, count=1):
    old_cpu, old_wall, old_count = totals.get(name, _ZERO)
    totals[name] = old_cpu + cpu, old_wall + wall, old_count + count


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
    )

    def __init__(self, name, deferred=False):
        self.name = name
        self.deferred = deferred
        if deferred:
            self.total_child_wall = 0

    def __enter__(self):
        try:
            state = _LOCAL.state
        except AttributeError:
            state = _thread_counters()
        self.state = state
        with state.lock:
            self.parent = state.current
            self.child_cpu = self.child_wall = 0
            self.start_wall = monotonic_ns()
            self.start_cpu = thread_time_ns()
            if self.parent is None and state.worker:
                state.gap(self.start_cpu)
            state.current = self
        return self

    def __exit__(self, *_exc):
        with self.state.lock:
            self._publish()

    def _publish(self):
        now = thread_time_ns()
        cpu = now - self.start_cpu
        wall = monotonic_ns() - self.start_wall
        parent = self.parent
        self.state.current = parent
        if parent is not None:
            parent.child_cpu += cpu
            parent.child_wall += wall
        elif self.state.loop is not None:
            self.state.loop_cpu += cpu
            self.state.loop_wall += wall
        elif self.state.worker:
            self.state.last_cpu = now
        cpu -= self.child_cpu
        if self.deferred:
            _record(self.state.totals, self.name, cpu, 0, count=0)
            self.total_child_wall += self.child_wall
        else:
            wall -= self.child_wall
            _record(self.state.totals, self.name, cpu, wall)
        return cpu, wall


REQUEST_PHASES = {
    "model.request_assembly": "prepare",
    "provider.send.openai_codex": "sdk_open",
    "provider.receive.openai_codex": "sse_parse",
}


class _SplitSpan(_Span):
    """Publish a parent and its exclusive slices together, only at scope exit."""

    __slots__ = ("last_cpu", "last_wall", "parts", "stage")

    def __init__(self, name):
        super().__init__(name)
        self.parts = {}
        self.stage = "turn.other.setup" if name == "turn.other" else REQUEST_PHASES[name]
        self.last_cpu = self.last_wall = 0

    def split(self, cpu, wall):
        _record(self.parts, self.stage, cpu - self.last_cpu, wall - self.last_wall)
        self.last_cpu, self.last_wall = cpu, wall

    def _parts(self, parts):
        if self.name != "turn.other":
            parts = {(key if key.startswith("request_cache.") else self.name + "." + key): row
                     for key, row in parts.items()}
        return parts

    def _publish(self):
        self.split(*super()._publish())
        _merge(self.state.totals, self._parts(self.parts))


def turn_stage(name):
    """Begin a fixed-label slice of the current turn, excluding nested phases."""
    state = getattr(_LOCAL, "state", None)
    if state is not None and isinstance(span := state.current, _SplitSpan) and span.name == "turn.other":
        with state.lock:
            span.split(thread_time_ns() - span.start_cpu - span.child_cpu,
                       monotonic_ns() - span.start_wall - span.child_wall)
            span.stage = name


def _request_span():
    state = getattr(_LOCAL, "state", None)
    if state is not None and isinstance(span := state.current, _SplitSpan) and span.name != "turn.other":
        return span
    return None


def stage(name, *, parent=None):
    """Switch fixed request detail, returning the previous suffix for nested work."""
    span = _request_span()
    if span is None or name is None or (parent is not None and span.name != parent):
        return None
    with span.state.lock:
        previous = span.stage
        span.split(thread_time_ns() - span.start_cpu - span.child_cpu,
                   monotonic_ns() - span.start_wall - span.child_wall)
        span.stage = name
    return previous


@contextmanager
def detail(name, *, parent=None):
    previous = stage(name, parent=parent)
    try:
        yield
    finally:
        if previous is not None:
            stage(previous)


def cache_event(name):
    """Count a fixed cache outcome only within a measured request."""
    if (span := _request_span()) is not None:
        with span.state.lock:
            _record(span.parts, "request_cache." + name, 0, 0)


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
    if not _ENABLED:
        return _DISABLED
    return _SplitSpan(name) if name in REQUEST_PHASES else _Span(name)


def phase_function(name):
    """Measure a synchronous function using the same exclusive scope semantics."""

    def decorate(func):
        if not _ENABLED:
            return func

        span_type = _SplitSpan if name == "turn.other" or name in REQUEST_PHASES else _Span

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
                pending = exc
            else:
                with span:
                    yielded = next(iterator) if sent is None else iterator.send(sent)
                continue
            try:
                with span:
                    yielded = throw(pending)
            finally:
                del pending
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
        with state.lock:
            _record(state.totals, name, 0, wall)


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
    with state.lock:
        if state.current is not None:
            state.loop = None
            return
        now = thread_time_ns()
        wall = monotonic_ns()
        if state.loop is not None and state.loop() is loop:
            _record(state.totals, "gateway.loop.between_phases", now - state.loop_cpu, wall - state.loop_wall)
        else:
            if state.worker:
                state.gap(now)
                state.worker = None
            state.loop = ref(loop)
        state.loop_cpu = now
        state.loop_wall = wall


def count_event(name):
    if _ENABLED:
        state = getattr(_LOCAL, 'state', None) or _thread_counters()
        with state.lock:
            _record(state.totals, name, 0, 0)


def transcript_read(kind, metrics):
    if _ENABLED:
        state = getattr(_LOCAL, 'state', None) or _thread_counters()
        prefix = 'gateway.rpc.session.transcript.worker.' + kind + '.'
        rows = {prefix + key: (0, 0, value) for key, value in metrics.items()}
        with state.lock:
            _merge(state.totals, rows)


def _open_cpu(state, now, rows):
    span = state.current
    while span is not None:
        cpu = now - span.start_cpu - span.child_cpu
        _merge(rows, {span.name: (cpu, 0, 0)})
        if isinstance(span, _SplitSpan):
            parts = {key: (value, 0, 0) for key, (value, _, _) in span.parts.items() if value}
            _merge(parts, {span.stage: (cpu - span.last_cpu, 0, 0)})
            _merge(rows, span._parts(parts))
        now = span.start_cpu
        span = span.parent
    if state.worker and state.current is None:
        _merge(rows, {state.worker: (now - state.last_cpu, 0, 0)})
    elif state.loop is not None:
        _merge(rows, {"gateway.loop.between_phases": (now - state.loop_cpu, 0, 0)})


class Publication(dict):
    def __init__(self, rows=()):
        super().__init__(rows)
        self.process_cpu_ns = time.process_time_ns()
        self.cut_cpu_ns = 0
        self.sampled_at = time.monotonic()
        self.wall_time = time.time()


def publication():
    """Project active CPU through the report edge without closing scopes or counting visits."""
    workers = threads()
    with _REGISTRY_LOCK, ExitStack() as locked:
        states = tuple(_LIVE)
        for state in states:
            locked.enter_context(state.lock)
        before = time.process_time_ns()
        sample_unscoped_workers(workers)
        clocks = [native_cpu_ns(state.tid) for state in states]
        result = Publication()
        result.cut_cpu_ns = result.process_cpu_ns - before
        retired = _RETIRED.copy()
        live = []
        for state, now in zip(states, clocks):
            if now is None and state.published is not None:
                rows = state.published
            else:
                rows = state.totals.copy()
                if now is not None:
                    _open_cpu(state, now, rows)
                    state.published = rows
            live.append(rows)
    result.update(_combined(retired, live))
    return result


def snapshot():
    """Return cumulative closed slices, including suspended tasks and threads that exited."""
    with _REGISTRY_LOCK:
        retired = _RETIRED.copy()
        live = []
        for state, totals in _LIVE.items():
            with state.lock:
                live.append(totals.copy())
    return _combined(retired, live)


def _combined(retired, live):
    for totals in live:
        _merge(retired, totals)
    retired.update(_GC_TOTALS.copy())
    return {
        name: {"cpu_ns": cpu, "wall_ns": wall, "count": count}
        for name, (cpu, wall, count) in retired.items()
    }
