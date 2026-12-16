"""Small provider deltas must not cause one full redaction pass per token."""
import pytest

from gateway import stream_consumer_redact as stream


@pytest.mark.parametrize('kind', [stream.ReasoningStream, stream.ViewerReplyStream])
def test_burst_redaction_work_is_bounded(monkeypatch, kind):
    scanned = []
    original = stream.settled_reply

    def count(text):
        scanned.append(len(text))
        return original(text)

    monkeypatch.setattr(stream, 'settled_reply', count)
    output = kind()
    text = 'word ' * 400
    chunks = [output.feed('word ') for _ in range(400)]
    assert any(chunks)
    assert ''.join(chunks) + output.finish() == text
    assert sum(scanned) <= 32 * len(text), (len(scanned), sum(scanned))
