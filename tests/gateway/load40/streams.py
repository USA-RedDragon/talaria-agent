import json
from random import Random


_WORDS = "river cedar stone trail ridge lake field coast path north grove point".split()


def _words(rng, count):
    first, *rest = rng.choices(_WORDS, k=count)
    return [first.capitalize(), *(" " + word for word in rest)]


def _arguments(args, rng):
    value = json.dumps(args, separators=(",", ":"), sort_keys=True)
    if len(value) < 12:
        value = value[:-1].ljust(11) + "}"
    start = 0
    while len(value) - start > 32:
        end = start + rng.randint(12, min(32, len(value) - start - 12))
        yield value[start:end]
        start = end
    yield value[start:]


def frames(kind, lane, turn, name, args, extra=()):
    key = f"{kind}_{lane}_{turn}"
    # Preserve the original per-lane content and argument splits even when
    # the live mix moves an odd-numbered lane to the Responses protocol.
    seed_kind = ("claude" if lane % 2 else "codex") if lane >= 0 else kind
    rng = Random(f"{seed_kind}_{lane}_{turn}")
    thinking = _words(rng, 100)
    text = _words(rng, 120)
    arguments = list(_arguments(args, rng)) if name is not None else []
    others = [(n, list(_arguments(a, rng))) for n, a in extra]
    if kind == "openrouter":
        yield from _router(key, thinking, text, name, arguments, others)
        return
    if kind == "codex":
        events = _codex(key, thinking, text, name, arguments, others)
    elif kind == "claude":
        events = _claude(key, thinking, text, name, arguments, others)
    else:
        raise ValueError(f"Unknown stream kind: {kind}")
    for sequence, event in enumerate(events):
        if kind == "codex":
            event["sequence_number"] = sequence
        yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def codex_writes(packets):
    """Flush created, completed reasoning and final answer at original deadlines.

    Keep every SSE byte. Adjacent deltas of one kind can now be batched by
    the real decoder, without removing the structural events it must visit.
    """
    boundary = next(
        i
        for i, packet in enumerate(packets)
        if packet.startswith(b"event: response.output_item.done\n")
    )
    yield 0, packets[0]
    yield boundary, b"".join(packets[1 : boundary + 1])
    yield len(packets) - 1, b"".join(packets[boundary + 1 :])


def _codex(key, thinking, text, name, arguments, others):
    response = dict(
        id=f"resp_{key}",
        object="response",
        created_at=1700000000,
        model="gpt-5.4",
        status="in_progress",
        output=[],
        tools=[],
        tool_choice="auto",
        parallel_tool_calls=True,
        usage=None,
    )
    yield dict(type="response.created", response=response)
    yield dict(type="response.in_progress", response=response)

    reasoning = dict(type="reasoning", id=f"rs_{key}", summary=[])
    yield dict(type="response.output_item.added", output_index=0, item=reasoning)
    summary = dict(type="summary_text", text="")
    pos = dict(item_id=reasoning["id"], output_index=0, summary_index=0)
    yield dict(type="response.reasoning_summary_part.added", part=summary, **pos)
    for chunk in thinking:
        yield dict(type="response.reasoning_summary_text.delta", delta=chunk, **pos)
    summary["text"] = "".join(thinking)
    yield dict(type="response.reasoning_summary_text.done", text=summary["text"], **pos)
    yield dict(type="response.reasoning_summary_part.done", part=summary, **pos)
    reasoning["summary"].append(summary)
    yield dict(type="response.output_item.done", output_index=0, item=reasoning)

    message = dict(
        type="message",
        id=f"msg_{key}",
        role="assistant",
        status="in_progress",
        content=[],
    )
    yield dict(type="response.output_item.added", output_index=1, item=message)
    part = dict(type="output_text", text="", annotations=[], logprobs=[])
    pos = dict(item_id=message["id"], output_index=1, content_index=0)
    yield dict(type="response.content_part.added", part=part, **pos)
    for chunk in text:
        yield dict(type="response.output_text.delta", delta=chunk, logprobs=[], **pos)
    part["text"] = "".join(text)
    yield dict(type="response.output_text.done", text=part["text"], logprobs=[], **pos)
    yield dict(type="response.content_part.done", part=part, **pos)
    message.update(status="completed", content=[part])
    yield dict(type="response.output_item.done", output_index=1, item=message)
    output = [reasoning, message]

    for index, (name, arguments) in enumerate(
        ([(name, arguments)] if name else []) + others, 2
    ):
        item_key = key if index == 2 else f"extra_{key}"
        call = dict(
            type="function_call",
            id=f"fc_{item_key}",
            call_id=f"call_{item_key}",
            name=name,
            arguments="",
            status="in_progress",
        )
        yield dict(type="response.output_item.added", output_index=index, item=call)
        pos = dict(item_id=call["id"], output_index=index)
        for chunk in arguments:
            yield dict(
                type="response.function_call_arguments.delta", delta=chunk, **pos
            )
        call.update(status="completed", arguments="".join(arguments))
        yield dict(
            type="response.function_call_arguments.done",
            arguments=call["arguments"],
            name=name,
            **pos,
        )
        yield dict(type="response.output_item.done", output_index=index, item=call)
        output.append(call)

    usage = dict(
        input_tokens=2048,
        input_tokens_details=dict(cached_tokens=1024),
        output_tokens=350,
        output_tokens_details=dict(reasoning_tokens=100),
        total_tokens=2398,
    )
    response.update(status="completed", output=output, usage=usage)
    yield dict(type="response.completed", response=response)


def _claude(key, thinking, text, name, arguments, others):
    message = dict(
        type="message",
        id=f"msg_{key}",
        role="assistant",
        model="claude-sonnet-4-6",
        content=[],
        stop_reason=None,
        stop_sequence=None,
        usage=dict(input_tokens=2048, output_tokens=1),
    )
    yield dict(type="message_start", message=message)
    for index, (field, chunks) in enumerate((("thinking", thinking), ("text", text))):
        block = {"type": field, field: ""}
        if field == "thinking":
            block["signature"] = ""
        yield dict(type="content_block_start", index=index, content_block=block)
        for chunk in chunks:
            delta = {"type": f"{field}_delta", field: chunk}
            yield dict(type="content_block_delta", index=index, delta=delta)
        if field == "thinking":
            signature = dict(type="signature_delta", signature=f"fixture_{key}")
            yield dict(type="content_block_delta", index=index, delta=signature)
        yield dict(type="content_block_stop", index=index)

    for index, (name, arguments) in enumerate(
        ([(name, arguments)] if name else []) + others, 2
    ):
        item_key = key if index == 2 else f"extra_{key}"
        tool = dict(type="tool_use", id=f"toolu_{item_key}", name=name, input={})
        yield dict(type="content_block_start", index=index, content_block=tool)
        for chunk in arguments:
            delta = dict(type="input_json_delta", partial_json=chunk)
            yield dict(type="content_block_delta", index=index, delta=delta)
        yield dict(type="content_block_stop", index=index)

    reason = "tool_use" if name is not None else "end_turn"
    yield dict(
        type="message_delta",
        delta=dict(stop_reason=reason, stop_sequence=None),
        usage=dict(output_tokens=350),
    )
    yield dict(type="message_stop")


def _router(key, thinking, text, name, arguments, others):
    def packet(delta, finish=None):
        obj = dict(
            id=f"chatcmpl-{key}",
            object="chat.completion.chunk",
            created=1700000000,
            model="deepseek/deepseek-v3.2",
            choices=[dict(index=0, delta=delta, finish_reason=finish)],
        )
        if finish:
            obj["usage"] = dict(
                prompt_tokens=2048, completion_tokens=350, total_tokens=2398
            )
        return f"data: {json.dumps(obj)}\n\n".encode()

    yield packet(dict(role="assistant"))
    for chunk in thinking:
        yield packet(dict(reasoning=chunk))
    for chunk in text:
        yield packet(dict(content=chunk))
    for idx, (tool, pieces) in enumerate([(name, arguments), *others]):
        uid = "call_" + ("extra_" if idx else "") + key
        yield packet(
            dict(
                tool_calls=[
                    dict(
                        index=idx,
                        id=uid,
                        type="function",
                        function=dict(name=tool, arguments=""),
                    )
                ]
            )
        )
        for chunk in pieces:
            yield packet(
                dict(tool_calls=[dict(index=idx, function=dict(arguments=chunk))])
            )
    yield packet({}, "tool_calls")
    yield b"data: [DONE]\n\n"
