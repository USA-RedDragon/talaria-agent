import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from agent import decision_ledger as dl
from agent.context_compressor import ContextCompressor


def _summary(ledger):
    return {"role": "user", "content": ContextCompressor._with_summary_prefix(dl.render(ledger))}


def _archive_text(entries):
    return "".join(entry.render() + "\n" for entry in entries)


def _uncached_user_lines(messages):
    ledger = dl.current(messages)
    archived = dl.parse(dl.LEDGER_HEADING + "\n" + Path(ledger.archive_path).read_text(encoding="utf-8"))
    return list(dict.fromkeys(e.render() for e in ledger.entries + archived.entries if e.section == "user"))


def _user_lines(messages):
    return [entry.render() for entry in dl._user_entries(messages)]


def test_unchanged_ledgers_do_not_reparse_at_tool_cadence(tmp_path, monkeypatch):
    archived = [
        dl.Entry(f"L{idx:06x}", "USER", f"Archived answer {idx}: " + "x" * 550,
                 "", {"answering": "Archived question " + "y" * 270})
        for idx in range(1_000, 3_500)
    ]
    raw = _archive_text(archived)
    assert len(raw.encode()) >= 2 * 1024**2
    messages_by_chat = []
    for chat in range(20):
        path = tmp_path / f"synthetic-{chat}.md"
        path.write_text(raw, encoding="utf-8")
        live = [dl.Entry(f"L{idx:06x}", "USER", f"Chat {chat}, answer {idx}") for idx in range(700)]
        messages = [_summary(dl.Ledger(live, len(archived), str(path)))]
        rows = dl._user_entries(messages)
        assert len(rows) == len(live) + len(archived)
        assert rows[-1].text == archived[-1].text
        messages_by_chat.append(messages)

    repetitions = 5
    start = time.thread_time_ns()
    for messages in messages_by_chat:
        for _ in range(repetitions):
            dl._user_entries(messages)
    micros_per_get = (time.thread_time_ns() - start) / (repetitions * len(messages_by_chat) * 1_000)

    decodes = 0
    opens = 0
    raw_decode = json.JSONDecoder.raw_decode
    open_path = Path.open

    def count_archive_opens(path, *args, **kwargs):
        nonlocal opens
        if path.parent == tmp_path and path.name.startswith("synthetic-"):
            opens += 1
        return open_path(path, *args, **kwargs)

    def count_decodes(*args, **kwargs):
        nonlocal decodes
        decodes += 1
        return raw_decode(*args, **kwargs)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", count_decodes)
    monkeypatch.setattr(Path, "open", count_archive_opens)
    for messages in messages_by_chat:
        dl._user_entries(messages)
    print(f"unchanged ledger: {micros_per_get:.1f} us/get; {decodes / len(messages_by_chat):.0f} decoded values/get; "
          f"{opens / len(messages_by_chat):.0f} archive opens/get")
    assert (decodes, opens) == (0, 0) and micros_per_get < 15_000, (decodes, opens, micros_per_get)


def test_archive_append_only_decodes_new_values(tmp_path, monkeypatch):
    path = tmp_path / "archive.md"
    old = [dl.Entry(f"L{idx:06x}", "USER", f"Answer {idx}") for idx in range(700)]
    path.write_text(_archive_text(old), encoding="utf-8")
    messages = [_summary(dl.Ledger(archived=len(old), archive_path=str(path)))]
    assert _user_lines(messages) == [e.render() for e in old]
    decodes = 0
    raw_decode = json.JSONDecoder.raw_decode

    def count_decodes(*args, **kwargs):
        nonlocal decodes
        decodes += 1
        return raw_decode(*args, **kwargs)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", count_decodes)
    appended = dl.Entry("Lffffff", "USER", "A fresh answer", fields={"answering": "What changed?"})
    with path.open("a", encoding="utf-8") as archive:
        archive.write(_archive_text([appended, old[0]]))
    assert _user_lines(messages) == [e.render() for e in [*old, appended]]
    assert decodes <= 3


def test_cached_entries_cannot_be_changed_by_a_caller(tmp_path):
    path = tmp_path / "archive.md"
    archived = dl.Entry("L000001", "USER", "Archived answer", fields={"answering": "Archived question?"})
    live = dl.Entry("L000002", "USER", "Live answer", fields={"answering": "Live question?"})
    path.write_text(_archive_text([archived]), encoding="utf-8")
    messages = [_summary(dl.Ledger([live], 1, str(path)))]
    first = dl._user_entries(messages)
    for value in first:
        try:
            value.status = "closed"
        except AttributeError:
            pass
        try:
            value.fields["answering"] = "Changed by the caller"
        except TypeError:
            pass
    first.clear()
    parsed = dl.current(messages)
    parsed.entries[0].fields.clear()
    parsed.entries.clear()
    assert _user_lines(messages) == [live.render(), archived.render()]


def test_archive_reads_match_fresh_parse_across_ledger_mutations(tmp_path):
    path = tmp_path / "archive.md"
    live = dl.Entry("L000001", "USER", "A live answer", fields={"answering": "Synthetic question?"})
    archived = dl.Entry("L000002", "USER", "An archived answer")
    path.write_text(_archive_text([archived]), encoding="utf-8")
    ledger = dl.Ledger([live], 1, str(path))
    messages = [_summary(ledger)]
    assert _user_lines(messages) == _uncached_user_lines(messages)

    op = {"op": "close", "id": live.id, "note": "Synthetic close note"}
    messages += [
        {"role": "assistant", "tool_calls": [{"id": "close", "function": {"name": "ledger"}}]},
        {"role": "tool", "tool_call_id": "close", "content": json.dumps({"ledger": op})},
    ]
    assert _user_lines(messages) == _uncached_user_lines(messages)
    assert "(closed)" in _user_lines(messages)[0]

    messages = [_summary(dl.bound(dl.current(messages), 1, "synthetic"))]
    assert _user_lines(messages) == _uncached_user_lines(messages)
    assert "(closed)" in _user_lines(messages)[1]

    last = dl.Entry("L000003", "USER", "A split row")
    row = last.render() + "\n"
    with path.open("a", encoding="utf-8") as archive:
        archive.write(row[:-4])
    assert _user_lines(messages) == _uncached_user_lines(messages)
    with path.open("a", encoding="utf-8") as archive:
        archive.write(row[-4:])
    assert _user_lines(messages) == _uncached_user_lines(messages)
    assert _user_lines(messages)[-1] == last.render()

    prefix_rewrite = dl.Entry(archived.id, "USER", "A rewritten archive prefix")
    path.write_text(_archive_text([prefix_rewrite, archived, live, last]), encoding="utf-8")
    assert _user_lines(messages) == _uncached_user_lines(messages)
    assert _user_lines(messages)[0] == prefix_rewrite.render()

    replacement = tmp_path / "replacement.md"
    replacement.write_text(_archive_text([last]), encoding="utf-8")
    replacement.replace(path)
    assert _user_lines(messages) == _uncached_user_lines(messages) == [last.render()]
    path.unlink()
    assert _user_lines(messages) == []


@pytest.mark.platforms("posix")
def test_archive_refreshes_after_independent_concurrent_writers(tmp_path):
    path = tmp_path / "archive.md"
    initial = dl.Entry("L000001", "USER", "Initial archive row")
    path.write_text(_archive_text([initial]), encoding="utf-8")
    messages = [_summary(dl.Ledger(archived=1, archive_path=str(path)))]
    assert _user_lines(messages) == [initial.render()]
    rows = [dl.Entry(f"L{idx:06x}", "USER", f"External answer {idx}") for idx in range(2, 18)]
    writer = "\n".join((
        "import os, sys",
        "fd = os.open(sys.argv[1], os.O_WRONLY | os.O_APPEND)",
        "print('ready', flush=True)",
        "sys.stdin.read(1)",
        "for row in sys.argv[2:]:",
        "    os.write(fd, row.encode('utf-8') + b'\\n')",
        "os.close(fd)",
    ))
    with (
        subprocess.Popen([sys.executable, "-c", writer, str(path), *[e.render() for e in rows[::2]]],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE) as left,
        subprocess.Popen([sys.executable, "-c", writer, str(path), *[e.render() for e in rows[1::2]]],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE) as right,
    ):
        assert left.stdout.readline() == right.stdout.readline() == b"ready\n"
        for proc in (left, right):
            proc.stdin.write(b"x")
            proc.stdin.flush()
        observed = _user_lines(messages)
        assert observed[0] == initial.render()
        assert set(observed) <= {e.render() for e in [initial, *rows]}
        assert left.wait(timeout=5) == right.wait(timeout=5) == 0
    assert _user_lines(messages) == _uncached_user_lines(messages)
    assert set(_user_lines(messages)) == {e.render() for e in [initial, *rows]}


def test_archive_replacement_cannot_hit_old_revision_with_equal_size_and_mtime(tmp_path):
    path = tmp_path / "archive.md"
    first = dl.Entry("L000001", "USER", "Original")
    second = dl.Entry("L000001", "USER", "Replaced")
    path.write_text(_archive_text([first]), encoding="utf-8")
    messages = [_summary(dl.Ledger(archived=1, archive_path=str(path)))]
    assert _user_lines(messages) == [first.render()]
    st = path.stat()
    replacement = tmp_path / "replacement.md"
    replacement.write_text(_archive_text([second]), encoding="utf-8")
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == st.st_size
    assert path.stat().st_mtime_ns == st.st_mtime_ns
    assert _user_lines(messages) == _uncached_user_lines(messages) == [second.render()]


def test_archive_preserves_legacy_headings_and_first_valid_id(tmp_path):
    path = tmp_path / "archive.md"
    messages = [_summary(dl.Ledger(archived=1, archive_path=str(path)))]
    first = dl.Entry("L000001", "CLARIFY", "Keep this answer", fields={"answering": "Synthetic question?"})
    duplicate = dl.Entry(first.id, "USER", "Wrong duplicate")
    path.write_bytes(
        (f'\r\n## Decision Ledger\r\n- [{first.id}] USER: "unterminated\r\n'
         f'{first.render()}\r\n{duplicate.render()}\r\n## Another heading\r\n'
         '- [L000002] USER: "Outside the ledger"\r\n').encode()
    )
    assert _user_lines(messages) == [first.render()]
    newest = dl.Entry("L000003", "USER", "Newest ledger block")
    with path.open("a", encoding="utf-8") as archive:
        archive.write(f"\n## Decision Ledger\n{newest.render()}\n")
    assert _user_lines(messages) == [newest.render()]


@pytest.mark.platforms("posix")
def test_inflight_old_archive_cannot_displace_new_revision(tmp_path, monkeypatch):
    path = tmp_path / "archive.md"
    replacement = tmp_path / "replacement.md"
    old = dl.Entry("L000001", "USER", "Old version")
    new = dl.Entry("L000002", "USER", "New version")
    path.write_text(_archive_text([old]), encoding="utf-8")
    replacement.write_text(_archive_text([new]), encoding="utf-8")
    messages = [_summary(dl.Ledger(archived=1, archive_path=str(path)))]
    opened = Event()
    resume = Event()
    opens = 0
    open_path = Path.open

    def pause_first_open(target, *args, **kwargs):
        nonlocal opens
        stream = open_path(target, *args, **kwargs)
        if target == path:
            opens += 1
            if opens == 1:
                opened.set()
                if not resume.wait(5):
                    stream.close()
                    raise TimeoutError("Archive replacement did not finish")
        return stream

    monkeypatch.setattr(Path, "open", pause_first_open)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_user_lines, messages)
        try:
            assert opened.wait(5)
            subprocess.run([sys.executable, "-c", "import os, sys; os.replace(*sys.argv[1:])",
                            str(replacement), str(path)], timeout=5, check=True)
            assert _user_lines(messages) == [new.render()]
        finally:
            resume.set()
        assert pending.result(timeout=5) == [old.render()]
    assert _user_lines(messages) == [new.render()]
    assert opens == 2


def test_archive_cache_keeps_recent_paths_and_bypasses_oversized_revisions(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "_archive_cache", OrderedDict())
    monkeypatch.setattr(dl, "_archive_cache_weight", 0)
    monkeypatch.setattr(dl, "_ARCHIVE_CACHE_WEIGHT_LIMIT", 1_000)
    opened = []
    open_path = Path.open
    chats = []
    for idx in range(4):
        path = tmp_path / f"{idx}.md"
        entry = dl.Entry(f"L{idx:06x}", "USER", "X" * (1_000 if idx == 3 else 10))
        path.write_text(_archive_text([entry]), encoding="utf-8")
        chats.append(([_summary(dl.Ledger(archived=1, archive_path=str(path)))], entry.render()))

    def record_open(path, *args, **kwargs):
        if path.parent == tmp_path:
            opened.append(path.name)
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", record_open)
    for idx in [0, 1, 0, 2, 3, 0, 2, 3, 1]:
        messages, expected = chats[idx]
        assert _user_lines(messages) == [expected]
    assert opened == ["0.md", "1.md", "2.md", "3.md", "3.md", "1.md"]
