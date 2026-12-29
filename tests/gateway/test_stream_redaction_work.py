"""Small provider deltas must not cause one full redaction pass per token."""
import random
import time

import pytest

from agent import redact_vault_values as vault
from agent import redact_secret_sources as sources
from hermes_constants import hermes_home_key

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


def test_long_reasoning_burst():
    output = stream.ReasoningStream()
    started = time.monotonic()
    chunks = []
    for i in range(20000):
        chunks.append(output.feed('word '))
        if i % 100 == 0:
            assert time.monotonic() - started < 5
    assert ''.join(chunks) + output.finish() == 'word ' * 20000
    assert time.monotonic() - started < 5


def test_slow_single_line_does_not_rescan_every_prefix(monkeypatch):
    monkeypatch.setattr(stream, 'monotonic', lambda: tick)
    output = stream.ReasoningStream()
    word = 'longword ' * 10
    scanned = []
    original = stream.settled_reply

    def measure(text):
        scanned.append(len(text))
        return original(text)

    monkeypatch.setattr(stream, 'settled_reply', measure)
    chunks = []
    for tick in range(100):
        chunks.append(output.feed(word))
    assert ''.join(chunks) + output.finish() == word * 100
    assert sum(scanned) <= 32 * len(word) * 100


def test_slow_deltas_retire_settled_lines(monkeypatch):
    # Slow provider: each chunk is eligible for an immediate preview.
    monkeypatch.setattr(stream, 'monotonic', lambda: tick)
    output = stream.ReasoningStream()
    line = 'Ordinary sentence about trees. ' * 3 + '\n'
    for tick in range(100):
        assert output.feed(line) == line
        assert len(output.raw) <= 2 * len(line)
    assert not output.finish()


@pytest.mark.parametrize('kind', [stream.ReasoningStream, stream.ViewerReplyStream])
def test_random_splits_match_the_full_scrub(monkeypatch, kind):
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', True)
    monkeypatch.setattr(vault, '_VAULT_REDACTION_VALUES', {})
    monkeypatch.setattr(sources, '_VALUES_BY_HOME', {})
    exact = 'rare purple\nlantern token'
    source = 'canary orange sailboat'
    shape = 'sk-' + 'a' * 40
    vault.register_vault_redaction_value(exact)
    sources.publish_secret_source_values(hermes_home_key(), {'API_KEY': source})
    text = ('Opening line.\n' + f'Test {exact} and {source} here.\n'
            + f'Authorization: Bearer {shape}\n'
            + '-----BEGIN PRIVATE KEY-----\nabcde1234567890\n-----END PRIVATE KEY-----\nDone.')
    expected = stream.redact_assistant_reply(text)
    assert all(secret not in expected for secret in (exact, source, shape))
    monkeypatch.setattr(stream, 'monotonic', lambda: at)
    rng = random.Random(42)
    for _ in range(12):
        output = kind()
        shown = ''
        at = 0
        while at < len(text):
            end = at + rng.randint(1, 26)
            shown += output.feed(text[at:end])
            assert expected.startswith(shown)
            at = end
        assert shown + output.finish() == expected


def test_empty_vault_avoids_scope_resolution_until_a_value_arrives(monkeypatch):
    monkeypatch.setattr(vault, '_VAULT_REDACTION_VALUES', {})
    monkeypatch.setattr(vault, '_REVISIONS', {})
    home = 'one'
    calls = []

    def scope():
        calls.append(home)
        return home

    monkeypatch.setattr(vault, '_vault_scope', scope)
    text = 'rare purple lantern'
    assert vault.redact_registered_vault_values(text) == text
    assert vault.vault_prefix_start('rare') == 4
    assert not calls
    vault.register_vault_redaction_value(text)
    assert vault.vault_prefix_start('rare') == 0
    assert vault.redact_registered_vault_values(text) == '«redacted-vault-secret»'
    home = 'two'
    assert vault.redact_registered_vault_values(text) == text
    assert vault.vault_prefix_start('rare') == 4
    home = 'one'
    vault.clear_vault_redaction_values()
    calls.clear()
    assert vault.redact_registered_vault_values(text) == text
    assert vault.vault_prefix_start('rare') == 4
    assert not calls
