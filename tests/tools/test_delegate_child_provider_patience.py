"""``delegation.stream_stale_giveup`` and ``delegation.auto_recovery_cycles`` give a background subagent its
own patience with an unresponsive provider. Unset, the child inherits the global values (upstream behavior)."""
from types import SimpleNamespace

from agent.chat_completion_helpers import _check_stale_giveup
from agent.chat_completion_local import stale_giveup
from agent.turn_recovery_autorecover import auto_recovery_cycles
from tools.delegate_tool import _apply_child_provider_patience


def _child():
    return SimpleNamespace(_auto_recovery_cycles=5, _consecutive_stale_streams=0)


def test_unset_keys_keep_the_inherited_values(monkeypatch):
    monkeypatch.delenv("HERMES_STREAM_STALE_GIVEUP", raising=False)
    child = _child()
    _apply_child_provider_patience(child, {})
    _apply_child_provider_patience(child, {"stream_stale_giveup": None, "auto_recovery_cycles": None})
    assert stale_giveup(child) == 5
    assert auto_recovery_cycles(child) == 5
    assert not hasattr(child, "_stream_stale_giveup")


def test_child_fails_after_one_stale_stream_and_skips_the_wait_ladder(monkeypatch):
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "5")
    child = _child()
    _apply_child_provider_patience(child, {"stream_stale_giveup": 1, "auto_recovery_cycles": 0})
    assert stale_giveup(child) == 1
    assert stale_giveup() == 5  # the parent and every other agent keep the global threshold
    assert auto_recovery_cycles(child) == 0
    _check_stale_giveup(child)
    child._consecutive_stale_streams = 1
    try:
        _check_stale_giveup(child)
    except RuntimeError as exc:
        assert "1 consecutive stale attempts" in str(exc)
    else:
        raise AssertionError("the breaker did not open after one stale stream")


def test_invalid_values_are_ignored_not_coerced():
    for bad in (True, -1, "soon", 1.5, [1]):
        child = _child()
        _apply_child_provider_patience(child, {"stream_stale_giveup": bad, "auto_recovery_cycles": bad})
        assert not hasattr(child, "_stream_stale_giveup"), bad
        assert child._auto_recovery_cycles == 5, bad
    child = _child()
    _apply_child_provider_patience(child, {"stream_stale_giveup": "2", "auto_recovery_cycles": "1"})
    assert (child._stream_stale_giveup, child._auto_recovery_cycles) == (2, 1)


def test_real_spawn_path_child_gets_its_own_patience(tmp_path, monkeypatch):
    """Through ``_build_child_agent`` with real AIAgents: the child takes the delegation keys, the parent
    keeps the global ones."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_STREAM_STALE_GIVEUP", raising=False)
    from run_agent import AIAgent
    from tools import delegate_tool as dt
    import tools.delegate_tool_config as dtc
    cfg = {"stream_stale_giveup": 1, "auto_recovery_cycles": 0}
    monkeypatch.setattr(dtc, "_load_config", lambda: cfg)
    kw = dict(api_key="k", base_url="https://api.example.com/v1", provider="custom",
              api_mode="chat_completions", model="example/model", platform="cli", quiet_mode=True,
              skip_context_files=True, skip_memory=True, save_trajectories=False, enabled_toolsets=["file"])
    parent = AIAgent(session_id="p", **kw)
    child = dt._build_child_agent(task_index=0, goal="g", context=None, toolsets=["file"], model=None,
                                  max_iterations=4, task_count=1, parent_agent=parent)
    try:
        assert (stale_giveup(child), auto_recovery_cycles(child)) == (1, 0)
        assert (stale_giveup(parent), auto_recovery_cycles(parent)) == (5, 5)
    finally:
        child.close()
        parent.close()
