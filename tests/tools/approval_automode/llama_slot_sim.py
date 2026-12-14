"""Offline model of llama-server's prompt reuse for a hybrid recurrent model (llama.cpp 39febd2ad, the judge-llama
build: Qwen3.6-35B-A3B, ``-np 8 -b 2048 -ub 1024 -cram 4096``, default ``--ctx-checkpoints 32``,
``--checkpoint-min-step 8192``, ``--slot-prompt-similarity 0.1``).

A recurrent state cannot be cut back to the first differing token, only replaced by a saved context checkpoint, so a
slot resumes at the newest checkpoint at or before the common prefix with the new prompt. Each rule below cites
tools/server/server-context.cpp (``sc``) or server-task.cpp (``st``) at that commit:

- slot choice with ``id_slot`` (sc:1797-1904): the requested slot; its prompt is kept when the common prefix is over
  10 % of the new prompt and at least half of the slot's tokens, else it is saved to the RAM prompt cache and the
  cached prompt (with its checkpoints) that keeps the most is loaded (st:1756-1913, entries under 25 % kept skipped).
- resume (sc:4189-4320): ``n_past`` = common prefix; when the slot's state ends past it, the newest checkpoint with
  ``n_tokens <= n_past`` is restored (else the prompt is read from 0); checkpoints past the resume point or past the
  common prefix are erased; at least one token is always evaluated.
- new checkpoints while reading the prompt (sc:4458-4588): a batch (``n_batch`` tokens) ends before a user message's
  start when that start is the last user message's, the slot has no checkpoint, or it lies more than
  ``checkpoint_min_step`` past the newest checkpoint; and ``4 + n_ubatch`` and 4 tokens before the prompt's end. A
  checkpoint (the state before the batch) is saved at a batch's start when the batch starts a user message or ends
  within ``n_ubatch`` of the prompt's end, and the slot has none, it is the last user message, it is near the end, or
  it lies more than ``checkpoint_min_step`` past the newest checkpoint.
- the checkpoint list (sc:2724-2787): at most ``n_ctx_checkpoints``; when full, older tasks' checkpoints within
  ``checkpoint_min_step`` of an earlier one go first, then the oldest.

Text is tokenized by ``tokenize`` (about 3.3 characters a token on review text, like the judge's own counts) and
rendered as Qwen ChatML; a user message's start is its ``<|im_start|>`` token (the template's user delimiter).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

N_BATCH = 2048
N_UBATCH = 1024
N_CTX_CHECKPOINTS = 32
CHECKPOINT_MIN_STEP = 8192
SLOT_PROMPT_SIMILARITY = 0.1
N_SLOTS = 8
#: prompt cache entries that fit ``-cram 4096`` (a ~20k-token judge prompt saves ~480 MiB, from the journal)
CACHE_ENTRIES = 8

_TOKEN = re.compile(r"<\|[a-z_]+\|>|\n+| ?[A-Za-z]{1,7}|[A-Za-z]{1,7}| ?\d{1,3}| ?[^\sA-Za-z\d]{1,2}| +")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


def render(messages: list[dict]) -> tuple[list[str], list[int]]:
    """Tokens of the ChatML prompt (generation prompt with thinking off) and each user message's start."""
    toks: list[str] = []
    users: list[int] = []
    for m in messages:
        if m["role"] == "user":
            users.append(len(toks))
        toks += ["<|im_start|>", m["role"], "\n", *tokenize(m["content"].strip()), "<|im_end|>", "\n"]
    toks += ["<|im_start|>", "assistant", "\n", "<think>", "\n\n", "</think>", "\n\n"]
    return toks, users


def _lcp(a: list, b: list) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Checkpoint:
    n_tokens: int
    task: int


@dataclass
class Slot:
    tokens: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)


@dataclass
class Result:
    slot: int
    prompt: int
    cached: int
    rules: int  # the first user message's start

    @property
    def evaluated(self) -> int:
        return self.prompt - self.cached


class Server:
    def __init__(self, slots: int = N_SLOTS, gen: int = 8, cache_entries: int = CACHE_ENTRIES):
        self.slots = [Slot() for _ in range(slots)]
        self.cache: list[Slot] = []
        self.cache_entries = cache_entries
        self.gen = gen
        self.task = 0

    # sc:1797-1904, st:1756-1913
    def _choose(self, slot: Slot, toks: list) -> None:
        lcp = _lcp(slot.tokens, toks) if slot.tokens else 0
        sim = lcp / len(toks)
        keep = lcp / len(slot.tokens) if (slot.tokens and sim > SLOT_PROMPT_SIMILARITY) else 0.0
        if keep >= 0.5:
            return
        if slot.tokens and not any(_lcp(c.tokens, slot.tokens) == len(slot.tokens) for c in self.cache):
            self.cache = [c for c in self.cache if _lcp(c.tokens, slot.tokens) != len(c.tokens)]
            while len(self.cache) >= self.cache_entries:
                self.cache.pop(0)
            self.cache.append(Slot(list(slot.tokens), [Checkpoint(c.n_tokens, c.task) for c in slot.checkpoints]))
        f_keep = lcp / len(slot.tokens) if slot.tokens else -1.0
        f_sim = sim
        best = None
        for c in self.cache:
            n = _lcp(c.tokens, toks)
            k, s = n / len(c.tokens), n / len(toks)
            if k < 0.25:
                continue
            if f_keep < k and f_sim < s:
                f_keep, f_sim, best = k, s, c
        if best is not None:
            self.cache.remove(best)
            slot.tokens, slot.checkpoints = best.tokens, best.checkpoints

    def _create(self, slot: Slot, n_tokens: int) -> None:  # sc:2724-2787
        cps = slot.checkpoints
        if len(cps) + 1 >= N_CTX_CHECKPOINTS:
            last, kept = -1, []
            for c in cps:
                if c.task != self.task and last >= 0 and c.n_tokens <= last + CHECKPOINT_MIN_STEP:
                    continue
                last = c.n_tokens
                kept.append(c)
            cps[:] = kept
        while len(cps) >= N_CTX_CHECKPOINTS:
            cps.pop(0)
        cps[:] = [c for c in cps if c.n_tokens != n_tokens]
        cps.append(Checkpoint(n_tokens, self.task))

    def request(self, slot_id: int, messages: list[dict]) -> Result:
        self.task += 1
        toks, users = render(messages)
        n = len(toks)
        slot = self.slots[slot_id]
        self._choose(slot, toks)
        # sc:4189-4320
        n_past = _lcp(slot.tokens, toks)
        n_prefix = n_past
        pos_next = n_past
        if 0 < n_past <= len(slot.tokens):
            thold = pos_next - (0 if n_past < n else 1)
            if len(slot.tokens) - 1 >= thold:  # the recurrent state is at the slot's end, past the prefix
                found = None
                for c in reversed(slot.checkpoints):
                    # pos_min = pos_max = n_tokens - 1 for a recurrent state
                    if c.n_tokens - 1 > pos_next:
                        continue
                    if c.n_tokens - 1 < thold or c.n_tokens - 1 == 0:
                        found = c
                        break
                if found is None:
                    pos_next = n_past = 0
                else:
                    pos_next = min(pos_next, found.n_tokens)
                    n_past = min(pos_next, found.n_tokens)
        slot.checkpoints = [c for c in slot.checkpoints if not (c.n_tokens - 1 > pos_next or c.n_tokens > n_prefix)]
        if n_past == n and n_past > 0:
            n_past -= 1
        cached = n_past
        # sc:4458-4588
        user_set = set(users)
        last_user = users[-1] if users else -1
        cur = n_past
        while cur < n:
            start = cur
            while cur < n and cur - start < N_BATCH:
                cur += 1
                if cur in user_set and cur < n:
                    cps = slot.checkpoints
                    if cur == last_user or not cps or cur > cps[-1].n_tokens + CHECKPOINT_MIN_STEP:
                        break
                if any(n == cur + min(N_BATCH, off) for off in (4 + N_UBATCH, 4)):
                    break
            near_end = n < cur + N_UBATCH
            is_user = start in user_set
            do = True
            if cur < n and not is_user and not near_end:
                do = False
            if start == 0:
                do = False  # nothing in memory yet (pos_min < 0)
            cps = slot.checkpoints
            do = do and (not cps or start == last_user or near_end
                         or start > cps[-1].n_tokens + CHECKPOINT_MIN_STEP)
            if do:
                self._create(slot, start)
        slot.tokens = toks + ["<gen>"] * self.gen
        return Result(slot_id, n, cached, users[0] if users else 0)
