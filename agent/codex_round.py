"""Turn-local Responses request fragments, after all hooks and the SDK scalar transform."""

from __future__ import annotations

import os
from collections import OrderedDict
from sys import getsizeof
from threading import RLock
from weakref import ref

from agent import phase_cpu

from agent.sdk_transform_bypass import (
    bypass_sdk_request_transform,
    sdk_transform_enabled,
)

_MAX_BYTES = 2 * 1024 * 1024
_MAX_ITEMS = 4096
_ESTIMATE_TEXT_BYTES = 16 * 1024 * 1024


def snapshot(value):
    """Detach every container; only exact JSON primitives can be shared with hooks."""
    kind = type(value)
    if kind is str or value is None or kind is bool or kind is int or kind is float:
        return value
    if kind is dict:
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("not a plain JSON key")
            result[key] = snapshot(item)
        return result
    if kind is list:
        return list(map(snapshot, value))
    raise TypeError("not plain JSON")


def matches(saved, value):
    """Unlike ==, preserve key order, signed zero and integer vs boolean vs float."""
    if saved is value:
        return True
    kind = type(saved)
    if kind is not type(value):
        return False
    if kind is dict:
        if len(saved) != len(value):
            return False
        for (k, v), (key, item) in zip(saved.items(), value.items()):
            if (
                type(key) is not str
                or k != key
                or (v is not item and not matches(v, item))
            ):
                return False
        return True
    if kind is list:
        return len(saved) == len(value) and all(map(matches, saved, value))
    if kind is float:
        return saved.hex() == value.hex()
    return saved == value


_WIRE_EVENTS = {
    field: {reason: f"wire_{field}.{reason}" for reason in (
        "hit", "miss", "invalidate_shortened", "invalidate_revision", "invalidate_size", "invalidate_items",
        "skip_size", "skip_items", "skip_unsupported",
    )}
    for field in ("input", "tools")
}


_INPUT_BUDGET = 96 * 1024 * 1024
_input_lru = OrderedDict()
_input_lock = RLock()


def _forget_input(key):
    with _input_lock:
        _input_lru.pop(key, None)


class _InputPrefix:
    __slots__ = ("__weakref__", "entry", "key")

    def __init__(self):
        self.entry = None
        self.key = None

    def read(self):
        with _input_lock:
            if self.entry is not None:
                _input_lru.move_to_end(self.key)
            return self.entry

    def store(self, saved, encoded, row_bytes):
        weight = getsizeof(encoded) + getsizeof(saved) + row_bytes
        if weight > _INPUT_BUDGET:
            return False
        with _input_lock:
            if self.key is None:
                self.key = ref(self, _forget_input)
            _input_lru.pop(self.key, None)
            used = sum(_input_lru.values())
            while used + weight > _INPUT_BUDGET:
                key, size = _input_lru.popitem(last=False)
                used -= size
                oldest = key()
                if oldest is not None:
                    oldest.entry = None
            self.entry = saved, encoded, row_bytes
            _input_lru[self.key] = weight
        return True


def _array(cache, field, rows, dumps):
    events = _WIRE_EVENTS[field]
    prefix = cache.get(field)
    if field == "input":
        entry = prefix.read() if prefix is not None else None
        previous, encoded, row_bytes = entry or ((), b"[]", 0)
    else:
        previous, encoded = prefix or ((), b"[]")
    count = len(previous)
    replace_last = False
    invalidation = None
    if count:
        with phase_cpu.detail("wire_lookup"):
            if count > 1 and field == "input":
                if count - 1 > len(rows):
                    count, invalidation = 0, "invalidate_shortened"
                elif not all(map(matches, previous[:-1], rows)):
                    count, invalidation = 0, "invalidate_revision"
                elif count > len(rows) or not matches(previous[-1], rows[count - 1]):
                    invalidation = "invalidate_shortened" if count > len(rows) else "invalidate_revision"
                    count -= 1
                    replace_last = True
            elif count > len(rows):
                count, invalidation = 0, "invalidate_shortened"
            elif not all(map(matches, previous, rows)):
                count, invalidation = 0, "invalidate_revision"
    if invalidation is not None:
        phase_cpu.cache_event(events[invalidation])
    phase_cpu.cache_event(events["hit" if count else "miss"])
    if count and count == len(rows) and not replace_last:
        with phase_cpu.detail("wire_hit"):
            return encoded
    label = "wire_rebuild" if invalidation is not None else "wire_append" if count else "wire_miss"
    with phase_cpu.detail(label):
        if count:
            end = len(encoded) - 1
            if replace_last:
                end -= len(dumps(previous[-1])) + 1
                previous = previous[:-1]
            tail = snapshot(rows[count:])
            saved = previous + tail
            suffix = b"," + dumps(tail)[1:] if tail else b"]"
            encoded = b"".join((memoryview(encoded)[:end], suffix))
        else:
            saved = snapshot(rows)
            encoded = dumps(saved)
        over_bytes = len(encoded) > (_INPUT_BUDGET if field == "input" else _MAX_BYTES)
        if not over_bytes and len(rows) <= _MAX_ITEMS:
            if field == "input":
                if count:
                    if replace_last:
                        row_bytes -= _retained_size(entry[0][-1])
                    row_bytes += sum(map(_retained_size, tail))
                else:
                    row_bytes = sum(map(_retained_size, saved))
                prefix = prefix or _InputPrefix()
                over_bytes = not prefix.store(saved, encoded, row_bytes)
                if not over_bytes:
                    cache[field] = prefix
            else:
                cache[field] = saved, encoded
        if over_bytes or len(rows) > _MAX_ITEMS:
            phase_cpu.cache_event(events["skip_size" if over_bytes else "skip_items"])
            if cache.pop(field, None) is not None:
                phase_cpu.cache_event(events["invalidate_size" if over_bytes else "invalidate_items"])
        return encoded


def _scalars(cache, scalars, dumps):
    saved, encoded = cache.get("scalars", (None, None))
    if saved is not None and matches(saved, scalars):
        phase_cpu.cache_event("wire_scalars.hit")
        return encoded
    phase_cpu.cache_event("wire_scalars.miss")
    if saved is not None:
        phase_cpu.cache_event("wire_scalars.invalidate_revision")
    try:
        saved = snapshot(scalars)
    except (TypeError, RecursionError):
        phase_cpu.cache_event("wire_scalars.skip_unsupported")
        return dumps(scalars)[:-1]
    encoded = dumps(saved)[:-1]
    if len(encoded) <= _MAX_BYTES:
        cache["scalars"] = saved, encoded
    else:
        phase_cpu.cache_event("wire_scalars.skip_size")
    return encoded


def create_stream(agent, client, kwargs):
    """Use a request-private resource, never edit the client's shared methods or stream.

    The pinned synchronous SDK merges the two bypassed fields last, in order.
    Keep its original transform for every other field and for unknown shapes.
    """
    import openai

    def standard(reason="wire_input.bypass_sdk"):
        phase_cpu.cache_event(reason)
        return client.responses.create(**bypass_sdk_request_transform(kwargs))

    cache = getattr(agent, "_codex_round_cache", None)
    extra = kwargs.get("extra_body")
    if type(cache) is not dict or getattr(agent, "provider", None) != "openai-codex":
        return standard("wire_input.bypass_disabled")
    if getattr(openai, "__version__", None) != "2.54.0" or type(client) is not openai.OpenAI:
        return standard()
    if extra is not None and (type(extra) is not dict or "input" in extra or "tools" in extra):
        return standard("wire_input.bypass_override")
    if type(kwargs.get("input")) is not list:
        return standard("wire_input.bypass_shape")
    if len(kwargs["input"]) < 8:
        return standard("wire_input.bypass_short")
    if "tools" in kwargs and type(kwargs["tools"]) is not list:
        return standard("wire_tools.bypass_shape")
    if sdk_transform_enabled():
        return standard("wire_input.bypass_transform")
    from openai._base_client import _merge_mappings, openapi_dumps
    from openai._utils import strip_not_given
    from openai.resources.responses import Responses

    if type(client.responses) is not Responses or "create" in vars(client.responses):
        return standard()
    request = dict(kwargs)
    request.pop("extra_body", None)
    field = "input"
    try:
        fragments = [
            b',"input":',
            _array(cache, "input", request.pop("input"), openapi_dumps),
        ]
        if "tools" in request:
            field = "tools"
            fragments.extend(
                (
                    b',"tools":',
                    _array(cache, "tools", request.pop("tools"), openapi_dumps),
                )
            )
    except (TypeError, RecursionError):
        phase_cpu.cache_event(_WIRE_EVENTS[field]["skip_unsupported"])
        return standard()

    def post(path, *, body, options, **params):
        with phase_cpu.detail("wire_serialize"):
            scalars = _merge_mappings(strip_not_given(body), strip_not_given(extra or {}))
            content = None
            if scalars and "input" not in scalars and "tools" not in scalars:
                content = b"".join((_scalars(cache, scalars, openapi_dumps), *fragments, b"}"))
        if content is None:
            return standard()
        return client.post(path, content=content, options=options, **params)

    resource = Responses(client)
    resource._post = post
    return resource.create(**request)


def _retained_size(value):
    size = getsizeof(value)
    if type(value) is dict:
        size += sum(getsizeof(k) + _retained_size(v) for k, v in value.items())
    elif type(value) is list:
        size += sum(map(_retained_size, value))
    return size


_PREFIX_EVENTS = {
    field: {reason: f"{field}.{reason}" for reason in (
        "hit", "miss", "invalidate_scope", "invalidate_shortened", "invalidate_revision",
        "skip_size", "skip_items", "skip_unsupported", "skip_output_items", "skip_output_unsupported",
    )}
    for field in ("history", "replay")
}


def _copy_assembly_output(value):
    copied = value.copy()
    items = value.items() if type(value) is dict else enumerate(value)
    for key, child in items:
        kind = type(child)
        if kind is dict or kind is list:
            copied[key] = _copy_assembly_output(child)
    return copied


class RequestPrefix:
    """Project a detached suffix and publish its continuation only after success."""

    def __init__(self, cache, field, key, rows):
        self.cache, self.field, self.key = cache, field, key
        self.output, self.state, self.start = [], None, 0
        self.source, self.size, self.text = [], 0, 0
        self._compare = assembly_prefix_matcher()
        prior = cache.get(field)
        events = _PREFIX_EVENTS[field]
        if prior:
            if prior[0] != key:
                phase_cpu.cache_event(events["invalidate_scope"])
            elif len(prior[1]) > len(rows):
                phase_cpu.cache_event(events["invalidate_shortened"])
            elif not all(map(self._compare, prior[1], rows)):
                phase_cpu.cache_event(events["invalidate_revision"])
            else:
                _, self.source, self.output, self.state, self.size, self.text = prior
                self.start = len(self.source)
        phase_cpu.cache_event(events["hit" if self.start else "miss"])
        revision, self.size, self.text, skipped = _bounded_revision(
            rows, self.start, self.size, self.text, cold=not self.start,
        )
        if skipped:
            phase_cpu.cache_event(events[skipped])
        self.source = self.source + revision
        self.end = len(self.source)
        self.tail = _copy_assembly_output(revision) + rows[self.end :]
        if not revision:
            self.cache = None

    def copy_output(self):
        """Detach already-validated cached output without revalidating its leaves."""
        if self._compare is _match_assembly_row:
            return _copy_assembly_output(self.output)
        return snapshot(self.output)

    def save(self, output, state=None):
        if self.cache is None:
            return
        if len(output) > _MAX_ITEMS:
            phase_cpu.cache_event(_PREFIX_EVENTS[self.field]["skip_output_items"])
            return
        try:
            rendered = snapshot(output[len(self.output) :])
        except (TypeError, RecursionError):
            phase_cpu.cache_event(_PREFIX_EVENTS[self.field]["skip_output_unsupported"])
            return
        self.cache[self.field] = (
            self.key,
            self.source,
            self.output + rendered,
            state,
            self.size,
            self.text,
        )


def _estimate_snapshot(value):
    """Detach JSON containers and budget borrowed immutable strings separately."""
    kind = type(value)
    if kind is str:
        return value, 0, getsizeof(value)
    if value is None or kind is bool or kind is int or kind is float:
        return value, getsizeof(value), 0
    structure = text = 0
    if kind is dict:
        saved = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("not a plain JSON key")
            saved[key], nested, borrowed = _estimate_snapshot(item)
            structure += nested
            text += getsizeof(key) + borrowed
    elif kind is list:
        saved = []
        for item in value:
            child, nested, borrowed = _estimate_snapshot(item)
            saved.append(child)
            structure += nested
            text += borrowed
    else:
        raise TypeError("not plain JSON")
    return saved, structure + getsizeof(saved), text


def _bounded_revision(rows, start, size, text, *, cold=False):
    revision = []
    for row in rows[start:_MAX_ITEMS]:
        try:
            saved, structure, borrowed = _estimate_snapshot(row)
        except (TypeError, RecursionError):
            return revision, size, text, "skip_unsupported"
        if (size + structure > _MAX_BYTES or text + borrowed > _ESTIMATE_TEXT_BYTES
                or structure + borrowed > _MAX_BYTES
                or (cold and size + text + structure + borrowed > _MAX_BYTES)):
            return revision, size, text, "skip_size"
        revision.append(saved)
        size += structure
        text += borrowed
    return revision, size, text, "skip_items" if len(rows) > _MAX_ITEMS else None


def _match_assembly_row(saved, current):
    if saved is current:
        return True
    kind = type(saved)
    if kind is not type(current):
        return False
    if kind is dict:
        if len(saved) != len(current):
            return False
        for (key, left), (other, right) in zip(saved.items(), current.items()):
            if key is not other and (type(other) is not str or key != other):
                return False
            if left is not right and not _match_assembly_row(left, right):
                return False
        return True
    if kind is list:
        size = len(saved)
        if size != len(current):
            return False
        if size == 1:
            return _match_assembly_row(saved[0], current[0])
        return all(map(_match_assembly_row, saved, current))
    return saved.hex() == current.hex() if kind is float else saved == current


def clean_prefix_length(cache, field, rows, sanitize):
    """Certify only detached plain rows unchanged by this exact sanitizer."""
    if field not in cache:
        cache[field] = None
        phase_cpu.cache_event(f"{field}.miss")
        return 0
    previous, size, text = cache[field] or ([], 0, 0)
    count = len(previous)
    if count > len(rows) or not all(map(_match_assembly_row, previous, rows)):
        cache.pop(field, None)
        phase_cpu.cache_event(f"{field}.invalidate_revision")
        phase_cpu.cache_event(f"{field}.miss")
        return 0
    phase_cpu.cache_event(f"{field}.hit" if count else f"{field}.miss")
    revision, size, text, skipped = _bounded_revision(rows, count, size, text)
    if skipped:
        phase_cpu.cache_event(f"{field}.{skipped}")
    if revision and not sanitize(revision):
        committed = previous + revision
        cache[field] = committed, size, text
        return len(committed)
    return count


def assembly_prefix_matcher():
    return _match_assembly_row if os.environ.get("TALARIA_NATIVE_ROUND", "on") == "on" else matches


def estimate_messages(cache, messages, *, charge_stale_thinking):
    """Reprice revised rows independently: a volatile system prompt must not evict history."""
    from agent.image_token_cost import current_image_token_cost
    from agent.model_metadata import (
        _estimate_message_tokens_cached,
        _strip_stale_thinking_for_estimate,
    )

    if not charge_stale_thinking:
        messages = _strip_stale_thinking_for_estimate(messages)
    cost = current_image_token_cost()
    price, previous = cache.get("estimate", (None, ()))
    entries = []
    total = size = text = 0
    hit = revised = False
    compare = assembly_prefix_matcher()
    for index, row in enumerate(messages):
        if index >= _MAX_ITEMS:
            phase_cpu.cache_event("estimate.skip_items")
            break
        prior = previous[index] if index < len(previous) else None
        if prior is not None and compare(prior[0], row):
            saved, tokens, retained, borrowed = prior
            if price != cost:
                tokens = None
        else:
            revised |= prior is not None
            try:
                saved, retained, borrowed = _estimate_snapshot(row)
            except (TypeError, RecursionError):
                phase_cpu.cache_event("estimate.skip_unsupported")
                break
            tokens = None
        size += retained + 128
        text += borrowed
        if size > _MAX_BYTES or text > _ESTIMATE_TEXT_BYTES or retained + borrowed > _MAX_BYTES:
            phase_cpu.cache_event("estimate.skip_size")
            break
        if tokens is None:
            tokens = _estimate_message_tokens_cached(saved, cost)
            entries.append((saved, tokens, retained, borrowed))
        else:
            hit = True
            entries.append(prior)
        total += tokens
    phase_cpu.cache_event("estimate.hit" if hit else "estimate.miss")
    if previous and price != cost:
        phase_cpu.cache_event("estimate.invalidate_cost")
    elif revised:
        phase_cpu.cache_event("estimate.invalidate_revision")
    elif len(messages) < len(previous):
        phase_cpu.cache_event("estimate.invalidate_shortened")
    cache["estimate"] = cost, entries
    return total + sum(
        _estimate_message_tokens_cached(row, cost) for row in messages[len(entries) :]
    )
