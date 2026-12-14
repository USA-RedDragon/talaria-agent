"""Known answers for llama_slot_sim, the model of judge-llama's prompt reuse (llama.cpp 39febd2ad, hybrid model).

Each case is a pattern of the live journals (judge-llama, 2026-12-13/14): t90 reviews as one user message resumed at
the rules (11,155 tokens) or 1,028 / 4 tokens before the previous prompt's end, and kept resuming at an older such
checkpoint while their prompts shared it; t91 reviews as several user messages resumed at the previous review's last
user start; a slot another client used got the rules back from the RAM prompt cache. bin/replay_journal.py (lane
notes) explains 97 of 98 t90 and 226 of 228 later requests from these rules and the prompt lengths alone.
"""

from __future__ import annotations

import string

from . import llama_slot_sim as sim

RULES = 400  # system prompt tokens in these cases; the first user message starts after it


def words(n: int, tag: str) -> str:
    """``n`` one-token words, distinct per ``tag``."""
    out = []
    for i in range(n):
        w, k = "", i
        for _ in range(4):
            w += string.ascii_lowercase[k % 26]
            k //= 26
        out.append(" " + tag + w)
    return "".join(out)


SYSTEM = words(RULES - 3 - 2, "s")  # "<|im_start|>system\n" + words + "<|im_end|>\n"


def prompt(*users: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}] + [{"role": "user", "content": u} for u in users]


def test_rules_end_where_the_first_user_message_starts():
    toks, users = sim.render(prompt(words(10, "a")))
    assert users == [RULES] and len(toks) == RULES + 3 + 10 + 2 + 7


def test_one_message_resumes_at_the_rules_when_more_than_1028_tokens_at_its_end_change():
    server = sim.Server(slots=1)
    shared = words(6000, "t")
    server.request(0, prompt(shared + words(1500, "x")))
    r = server.request(0, prompt(shared + words(80, "n") + words(1500, "y")))
    assert r.cached == RULES  # t90: 66 of 102 at exactly 11,155


def test_one_message_resumes_1028_tokens_before_the_previous_end_when_less_changes():
    server = sim.Server(slots=1)
    shared = words(6000, "t")
    first = server.request(0, prompt(shared + words(300, "x")))
    r = server.request(0, prompt(shared + words(80, "n") + words(300, "y")))
    assert r.cached == first.prompt - 1028


def test_the_same_prompt_again_resumes_4_tokens_before_its_end():
    server = sim.Server(slots=1)
    first = server.request(0, prompt(words(6000, "t")))
    r = server.request(0, prompt(words(6000, "t")))
    assert r.cached == first.prompt - 4  # t91 journal: a stage-1 retry


def test_an_older_checkpoint_is_reused_while_later_prompts_share_it():
    server = sim.Server(slots=1)
    shared = words(6000, "t")
    first = server.request(0, prompt(shared + words(300, "x")))
    # the second review's own end-1,028 checkpoint lies past what the third shares with it
    second = server.request(0, prompt(shared + words(1200, "n") + words(300, "y")))
    third = server.request(0, prompt(shared + words(1200, "m") + words(300, "z")))
    assert second.cached == third.cached == first.prompt - 1028  # t91 journal: 17,776 eight times on slot 7


def test_several_user_messages_resume_at_the_previous_last_user_start():
    server = sim.Server(slots=1)
    chunks = [words(500, f"c{i}") for i in range(12)]
    server.request(0, prompt(*chunks[:10], words(1500, "x")))
    last_user = sim.render(prompt(*chunks[:10], words(1500, "x")))[1][-1]
    r = server.request(0, prompt(*chunks[:10], chunks[10] + words(1500, "y")))
    assert r.cached == last_user


def test_a_user_start_becomes_a_checkpoint_only_8192_tokens_past_the_newest_one():
    server = sim.Server(slots=1)
    chunks = [words(600, f"c{i}") for i in range(30)]
    server.request(0, prompt(*chunks, words(1500, "x")))
    _toks, users = sim.render(prompt(*chunks, words(1500, "x")))
    made = [c.n_tokens for c in server.slots[0].checkpoints]
    mid = [u for u in users[1:-1] if u in made]
    assert users[0] in made and users[-1] in made
    assert mid and all(b - a > sim.CHECKPOINT_MIN_STEP for a, b in zip([users[0]] + mid, mid))


def test_a_slot_another_client_used_gets_the_rules_back_from_the_prompt_cache():
    server = sim.Server(slots=1)
    # a cached prompt is loaded only when the new prompt keeps a quarter of it (live: 11,155 of ~20k)
    server.request(0, prompt(words(300, "t")))
    server.request(0, [{"role": "system", "content": words(300, "o")}, {"role": "user", "content": words(200, "p")}])
    r = server.request(0, prompt(words(200, "q")))
    assert r.cached == RULES  # t91 journal, slot 0 21:32: an aux prompt, then a judge prompt resumed at 11,155
