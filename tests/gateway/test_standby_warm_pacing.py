"""A standby's warm-up never takes more than a share of a core from the node it shares with the gateway it replaces.

The warm-up (thousands of module imports, the skill index, the turn machinery) is ~8-13 CPU seconds that ran at
full speed beside the active gateway on a busy node, which starved the active one (health probes timed out). It
only has to finish before the old gateway lets go, so it runs paced: at most ``STANDBY_WARM_CPU_SHARE`` of a
core on average."""

import time

from gateway import standby_warm


def _burn(seconds):
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def test_the_pacer_holds_the_cpu_share():
    pacer = standby_warm.CpuPacer(0.25)
    started = time.monotonic()
    for _ in range(4):
        _burn(0.05)
        pacer.pace()
    wall = time.monotonic() - started
    assert wall >= 0.2 / 0.25 * 0.9  # 0.2 CPU seconds at a quarter core take at least ~0.8 s


def test_an_idle_pacer_does_not_sleep():
    pacer = standby_warm.CpuPacer(0.25)
    started = time.monotonic()
    pacer.pace()
    assert time.monotonic() - started < 0.05


def test_the_warm_up_paces_every_import_and_step(monkeypatch):
    paced = []
    monkeypatch.setattr(standby_warm.CpuPacer, "pace", lambda self: paced.append(1))
    monkeypatch.setattr(standby_warm, "recorded_warm_modules", lambda home: [])
    monkeypatch.setattr(standby_warm, "FIRST_TURN_MODULES", ("zz_not_a_module_hx", "zz_not_a_module_hx2"))
    for name in ("_warm_config", "_warm_openai_client", "_warm_skill_index", "_warm_contracts", "_warm_turn_machinery"):
        monkeypatch.setattr(standby_warm, name, lambda: None)
    standby_warm.warm_standby(None)
    assert len(paced) >= 2 + 5
