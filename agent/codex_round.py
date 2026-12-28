"""Turn-local Responses request fragments, after all hooks and the SDK scalar transform."""

from __future__ import annotations

from agent.sdk_transform_bypass import (
    bypass_sdk_request_transform,
    sdk_transform_enabled,
)

_MAX_BYTES = 2 * 1024 * 1024
_MAX_ITEMS = 4096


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


def _array(cache, field, rows, dumps):
    previous, encoded = cache.get(field, ([], b"[]"))
    count = len(previous)
    end = len(encoded) - 1
    if count > 1 and field == "input":
        if count - 1 > len(rows) or not all(map(matches, previous[:-1], rows)):
            count = 0
        elif count > len(rows) or not matches(previous[-1], rows[count - 1]):
            end -= len(dumps(previous[-1])) + 1
            previous = previous[:-1]
            count -= 1
    elif count > len(rows) or not all(map(matches, previous, rows)):
        count = 0
    if count and count == len(rows) and end == len(encoded) - 1:
        return encoded
    if count:
        tail = snapshot(rows[count:])
        saved = previous + tail
        suffix = b"," + dumps(tail)[1:] if tail else b"]"
        encoded = b"".join((memoryview(encoded)[:end], suffix))
    else:
        saved = snapshot(rows)
        encoded = dumps(saved)
    if len(encoded) <= _MAX_BYTES and len(rows) <= _MAX_ITEMS:
        cache[field] = saved, encoded
    else:
        cache.pop(field, None)
    return encoded


def _scalars(cache, scalars, dumps):
    saved, encoded = cache.get("scalars", (None, None))
    if saved is not None and matches(saved, scalars):
        return encoded
    try:
        saved = snapshot(scalars)
    except (TypeError, RecursionError):
        return dumps(scalars)[:-1]
    encoded = dumps(saved)[:-1]
    if len(encoded) <= _MAX_BYTES:
        cache["scalars"] = saved, encoded
    return encoded


def create_stream(agent, client, kwargs):
    """Use a request-private resource, never edit the client's shared methods or stream.

    The pinned synchronous SDK merges the two bypassed fields last, in order.
    Keep its original transform for every other field and for unknown shapes.
    """
    import openai

    def standard():
        return client.responses.create(**bypass_sdk_request_transform(kwargs))

    cache = getattr(agent, "_codex_round_cache", None)
    extra = kwargs.get("extra_body")
    if (
        type(cache) is not dict
        or getattr(agent, "provider", None) != "openai-codex"
        or getattr(openai, "__version__", None) != "2.54.0"
        or type(client) is not openai.OpenAI
        or (
            extra is not None
            and (type(extra) is not dict or "input" in extra or "tools" in extra)
        )
        or type(kwargs.get("input")) is not list
        or len(kwargs["input"]) < 8
        or ("tools" in kwargs and type(kwargs["tools"]) is not list)
        or sdk_transform_enabled()
    ):
        return standard()
    from openai._base_client import _merge_mappings, openapi_dumps
    from openai._utils import strip_not_given
    from openai.resources.responses import Responses

    if type(client.responses) is not Responses or "create" in vars(client.responses):
        return standard()
    request = dict(kwargs)
    request.pop("extra_body", None)
    try:
        fragments = [
            b',"input":',
            _array(cache, "input", request.pop("input"), openapi_dumps),
        ]
        if "tools" in request:
            fragments.extend(
                (
                    b',"tools":',
                    _array(cache, "tools", request.pop("tools"), openapi_dumps),
                )
            )
    except (TypeError, RecursionError):
        return standard()

    def post(path, *, body, options, **params):
        scalars = _merge_mappings(strip_not_given(body), strip_not_given(extra or {}))
        if not scalars or "input" in scalars or "tools" in scalars:
            return standard()
        content = b"".join((_scalars(cache, scalars, openapi_dumps), *fragments, b"}"))
        return client.post(path, content=content, options=options, **params)

    resource = Responses(client)
    resource._post = post
    return resource.create(**request)


def _retained_size(value):
    from sys import getsizeof

    size = getsizeof(value)
    if type(value) is dict:
        size += sum(getsizeof(k) + _retained_size(v) for k, v in value.items())
    elif type(value) is list:
        size += sum(map(_retained_size, value))
    return size


class RequestPrefix:
    """Project a detached suffix and publish its continuation only after success."""

    def __init__(self, cache, field, key, rows):
        self.cache, self.field, self.key = cache, field, key
        self.output, self.state, self.start = [], None, 0
        self.source, self.size = [], 0
        prior = cache.get(field)
        if (
            prior
            and prior[0] == key
            and len(prior[1]) <= len(rows)
            and all(map(matches, prior[1], rows))
        ):
            _, self.source, self.output, self.state, self.size = prior
            self.start = len(self.source)
        revision = []
        for row in rows[self.start : _MAX_ITEMS]:
            try:
                saved = snapshot(row)
                size = self.size + _retained_size(saved)
            except (TypeError, RecursionError):
                break
            if size > _MAX_BYTES:
                break
            revision.append(saved)
            self.size = size
        self.source = self.source + revision
        self.end = len(self.source)
        self.tail = snapshot(revision) + rows[self.end :]
        if not revision:
            self.cache = None

    def save(self, output, state=None):
        if self.cache is None or len(output) > _MAX_ITEMS:
            return
        try:
            rendered = snapshot(output[len(self.output) :])
        except (TypeError, RecursionError):
            return
        self.cache[self.field] = (
            self.key,
            self.source,
            self.output + rendered,
            state,
            self.size,
        )


def estimate_messages(cache, messages, *, charge_stale_thinking):
    """Reuse cumulative estimates only through the first differing wire row."""
    from agent.image_token_cost import current_image_token_cost
    from agent.model_metadata import (
        _estimate_message_tokens_cached,
        _strip_stale_thinking_for_estimate,
    )

    if not charge_stale_thinking:
        messages = _strip_stale_thinking_for_estimate(messages)
    cost = current_image_token_cost()
    price, previous = cache.get("estimate", (None, ()))
    count = total = size = 0
    if price == cost:
        for (saved, tokens, retained), row in zip(previous, messages):
            if not matches(saved, row):
                break
            count += 1
            total, size = tokens, retained
    entries = list(previous[:count])
    for row in messages[count:]:
        if len(entries) >= _MAX_ITEMS:
            break
        try:
            saved = snapshot(row)
            size += _retained_size(saved)
        except (TypeError, RecursionError):
            break
        if size > _MAX_BYTES:
            break
        total += _estimate_message_tokens_cached(saved, cost)
        entries.append((saved, total, size))
    cache["estimate"] = cost, entries
    return total + sum(
        _estimate_message_tokens_cached(row, cost) for row in messages[len(entries) :]
    )
