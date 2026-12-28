"""Incremental sandbox log reads for ProcessRegistry's non-local poller."""

import re
from typing import Any, NamedTuple

_HEADER = re.compile(r"([0-9]{1,20}) ([0-9]{1,20}) (?:(run)|exit:([0-9]{0,9}))")


class LogDelta(NamedTuple):
    """One parsed ``log_delta_command`` reply. ``exit_code`` is ``None`` while the
    process runs; once it has exited it is the recorded code, or -1 when the
    wrapper recorded none."""
    size: int
    offset: int
    exit_code: int | None
    delta: str


def log_delta_command(quoted_log_path: str, offset: int, quoted_pid_path: str, quoted_exit_path: str) -> str:
    """Shell command that reads only the log bytes written since ``offset``
    (``cat``-ing the whole file every poll re-sends all output over docker/SSH)
    and reports the process status in the same exec (sandboxes rate-limit exec
    starts, so one poll must cost one).

    Prints one header line ``"<size> <offset> <status>"`` then the bytes in
    [offset, size). The status is ``run`` while ``kill -0`` on the pid file
    succeeds, else ``exit:<code>`` (``exit:`` with no digits when the exit file
    is missing or unreadable). It sits in the header line, ahead of the delta, so
    log content cannot forge it.

    The status is taken BEFORE the size: the wrapper shell writes the exit file
    only after the command it wraps has returned, so once the wrapper is gone its
    output is in the log, and the delta in that reply is the last of it.
    The size is read before the tail and the tail cut at that same size, so a
    growing file never sends a byte twice; a file that shrank was rotated or
    truncated, so the offset drops to 0 and the reader starts over.

    While the process runs, the window end is pulled back to a UTF-8 character
    boundary (the backend decodes each ``execute()`` result on its own, so a
    straddling multibyte char would become U+FFFD and break watch patterns at the
    seam): up to 3 trailing continuation bytes are held for the next poll and the
    header reports the trimmed size. After an exit no poll follows, so nothing is
    held back and a truncated trailing sequence is delivered (decoded as U+FFFD)."""
    return (
        f'P=$(cat {quoted_pid_path} 2>/dev/null); if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then T=run; '
        f"else T=\"exit:$(cat {quoted_exit_path} 2>/dev/null | tr -dc '0-9')\"; fi; "
        f"O={offset}; "
        f"S=$({{ wc -c < {quoted_log_path}; }} 2>/dev/null | tr -dc '0-9'); "
        f"S=${{S:-0}}; "
        f'if [ "$S" -lt "$O" ]; then O=0; fi; '
        f'case "$T" in exit:*) ;; *) '
        # Scan back up to 3 continuation bytes (octal 200-277) to the lead byte; if
        # the lead's declared length (3xx=2, 34x-35x=3, 36x-37x=4) exceeds the bytes
        # present, trim to before it. Complete sequences and ASCII tails untouched.
        f'N=0; P=$S; while [ "$P" -gt "$O" ] && [ "$N" -lt 3 ]; do '
        f"B=$(tail -c +$P {quoted_log_path} 2>/dev/null | head -c 1 | od -An -to1 | tr -dc '0-9'); "
        f'case "$B" in 2[0-7][0-7]) P=$((P-1)); N=$((N+1));; *) break;; esac; done; '
        f'if [ "$N" -gt 0 ] || [ "$P" -eq "$S" ]; then '
        f"B=$(tail -c +$P {quoted_log_path} 2>/dev/null | head -c 1 | od -An -to1 | tr -dc '0-9'); "
        f'case "$B" in 3[0-3][0-7]) L=2;; 3[4-5][0-7]) L=3;; 3[6-7][0-7]) L=4;; *) L=1;; esac; '
        f'if [ "$L" -gt $((N+1)) ]; then S=$((P-1)); fi; fi; '
        f"esac; "
        f'echo "$S $O $T"; '
        f'if [ "$S" -gt "$O" ]; then '
        f"tail -c +$((O+1)) {quoted_log_path} 2>/dev/null | head -c $((S-O)); fi"
    )


def log_batch_command(reads: list[tuple[str, int, str, str]], tag: str, max_reads: int) -> str:
    """One shell command that polls several processes of one sandbox cheaply.

    ``reads`` holds ``(quoted_log_path, offset, quoted_pid_path, quoted_exit_path)`` per process.
    A first pass uses only shell builtins for liveness and one ``wc -c`` for every log size. A
    process that still runs and whose log is still ``offset`` bytes long gets the header
    ``"<offset> <offset> run"`` with no delta. Any other (log changed, process gone) gets a full
    ``log_delta_command`` read, at most ``max_reads`` of them, in order; the rest get no reply and
    are read on a later call. Each reply follows a line ``<tag>_<index>__``, and ``<tag>_end__``
    closes the output."""
    status = "".join(
        f"P_{i}=; read -r P_{i} <{pid}; if [ -n \"$P_{i}\" ] && kill -0 \"$P_{i}\"; then T_{i}=run; else E=; read -r E <{exit_path}; "
        f"case $E in *[!0-9]*) E=;; esac; T_{i}=exit:$E; fi; "
        for i, (_, _, pid, exit_path) in enumerate(reads))
    logs = " ".join(log for log, _, _, _ in reads)
    cases = "".join(f"{log}) S_{i}=$N;; " for i, (log, _, _, _) in enumerate(reads))
    replies = "".join(
        f'S=${{S_{i}:-0}}; if [ "$T_{i}" = run ] && [ "$S" = {offset} ]; then '
        f"printf '\\n{tag}_{i}__\\n{offset} {offset} run\\n'; "
        f'elif [ "$R" -gt 0 ]; then R=$((R-1)); printf \'\\n{tag}_{i}__\\n\'; '
        f'if [ "$T_{i}" = run ]; then {{ {log_delta_command(log, offset, pid, exit_path)}; }}; '
        f'else O={offset}; if [ "$S" -lt "$O" ]; then O=0; fi; echo "$S $O $T_{i}"; '
        f'if [ "$S" -gt "$O" ]; then tail -c +$((O+1)) {log} 2>/dev/null | head -c $((S-O)); fi; fi; fi; '
        for i, (log, offset, pid, exit_path) in enumerate(reads))
    return (
        f"{{ {status}}} 2>/dev/null; "
        f"wc -c -- {logs} 2>/dev/null | {{ "
        f"while read -r N F; do case $F in {cases}esac; done; "
        f"R={int(max_reads)}; {replies}"
        f"printf '\\n{tag}_end__\\n'; }}"
    )


def parse_log_delta_reply(raw: str) -> LogDelta | None:
    """Parse a ``log_delta_command`` reply. ``None`` when it has no usable header
    (command failed, shell missing a tool): the caller drops that reply rather
    than act on a half-read value."""
    header, _, delta = raw.partition("\n")
    # ASCII digits only (``\d`` and ``str.isdigit`` accept other scripts), bounded
    # so ``int()`` cannot hit the interpreter's digit limit on a mangled reply.
    match = _HEADER.fullmatch(header.strip())
    if match is None:
        return None
    size, offset, running, code = match.groups()
    exit_code = None if running else int(code) if code else -1
    return LogDelta(int(size), int(offset), exit_code, delta)


def fallback_exit_code(env: Any, quoted_pid_path: str, quoted_exit_path: str) -> int | None:
    """Separate liveness and exit-code reads for a reply the combined command
    could not deliver, so a backend that mangles it still sees the exit.
    ``None`` while the process looks alive, else the recorded code (-1 if none)."""
    check = env.execute(
        f"kill -0 \"$(cat {quoted_pid_path} 2>/dev/null)\" 2>/dev/null; echo $?", cwd="/", timeout=5,
        rewrite_compound_background=False)
    check_output = check.get("output", "").strip()
    if not check_output or check_output.splitlines()[-1].strip() == "0":
        return None
    exit_str = env.execute(f"cat {quoted_exit_path} 2>/dev/null", cwd="/", timeout=5,
                           rewrite_compound_background=False).get("output", "").strip()
    try:
        return int(exit_str.splitlines()[-1].strip())
    except (ValueError, IndexError):
        return -1
