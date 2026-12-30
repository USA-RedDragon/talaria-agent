"""Pre-barrier fixture: one durable compaction and a continued transcript per child."""

import json
from random import Random

from agent.authorship import user_row
from persistence.conversation.messages import NewMessage
from tools.delegate_tool_continue import _conversation

AUTHOR = {"by": "hermes", "kind": "subagent_task"}
WORDS = """workspace comparison reference measurement recorded column stable interval
control candidate verified launch database checks consistent output process command
response request entry window report table baseline experiment duration workers
storage service status resources gateway model result session timing transcript
implementation observed application sample matches average successful details""".split()


def _user(text, **kw):
    return NewMessage.from_live(user_row(text, AUTHOR, **kw))


def _tail(lane):
    rng = Random(lane)
    for n in range(112):
        key = f"seed-{lane}-{n}"
        yield _user(f"Review workspace trial {n}.")
        yield NewMessage(
            "assistant",
            "Checking the saved measurements.",
            tool_calls=(
                dict(
                    id=key,
                    type="function",
                    function=dict(
                        name="read_file",
                        arguments=json.dumps({"path": f"/work/files/trial-{n}"}),
                    ),
                ),
            ),
        )
        text = " ".join(rng.choices(WORDS, k=550))[:3550]
        yield NewMessage(
            "tool",
            json.dumps(dict(content=text)),
            tool_name="read_file",
            tool_call_id=key,
        )
        answer = f"Trial {n} matches the control."
        if n == 111:
            answer += f" load40-tail-{lane:02d}"
        yield NewMessage("assistant", answer)


def seed(run):
    child, lane = run.child, run.task_index
    store, sid = child.persistence, child.session_id
    assert f"LOAD40_LANE_{lane:02d}" in run.goal
    archive = []
    for i in range(512):
        text = f"load40-prior-generation sample {i}: " + "report data " * 32
        fields = dict(message_uid=f"archive-{sid}-{i}", timestamp=1700000000 + i)
        archive.append(
            NewMessage("assistant", text, **fields) if i % 2 else _user(text, **fields)
        )
    store.messages.append_batch(sid, archive)
    store.messages.compact(
        sid,
        [
            _user(
                f"LOAD40_LANE_{lane:02d} load40-summary-{lane:02d}: Prior workspace checks passed.",
                _compressed_summary=True,
            ),
            NewMessage("assistant", "I will review the next trials."),
        ],
    )
    store.messages.append_batch(sid, list(_tail(lane)))
    history = _conversation(store, sid)
    assert len(history) == 450, len(history)
    child._delegate_continue_history = history
