import os

from agent.delegation_provider import DelegationProvider


class Routes(DelegationProvider):
    name = "load40"

    def route_task(self, task, config):
        if os.environ.get("LOAD40_LIVE_PROVIDERS"):
            lane = task["index"]
            mixed = os.environ.get("LOAD40_ACCEPTANCE")
            if mixed and lane % 5 in (1, 3):
                return dict(
                    provider="openrouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_mode="chat_completions",
                    model="deepseek/deepseek-v3.2",
                )
            if lane % 10 == 5 and (not mixed or lane < 30):
                return dict(provider="claude-pool", model="claude-sonnet-4-6")
            return dict(
                provider="openai-codex",
                model="gpt-5.4",
                base_url="https://chatgpt.com/backend-api/codex",
                api_key="local",
            )
        if task["index"] % 2:
            return dict(
                model="claude-sonnet-4-5",
                base_url="http://model.fixture.test:9111/anthropic",
                api_mode="anthropic_messages",
                api_key="local",
            )
        return dict(
            model="gpt-5.4",
            base_url="http://model.fixture.test:9111/v1",
            api_mode="codex_responses",
            api_key="local",
        )


def register(ctx):
    ctx.register_delegation_provider(Routes())
    if os.environ.get("LOAD40_CHILD_HISTORY"):
        from .child_history import seed
        from tools.delegate_tool_child_run import _ChildRun

        original = _ChildRun.seed_workspace

        def seed_workspace(run):
            original(run)
            seed(run)
            if os.environ.get("LOAD40_ACCEPTANCE"):
                import threading
                from functools import wraps
                from pathlib import Path

                child = run.child
                converse = child.run_conversation

                @wraps(converse)
                def physical(*args, **kwargs):
                    tid = threading.get_native_id()
                    path = Path(f"/work/live-{run.task_index}")
                    path.write_text(f"{tid} {child.session_id} {child.provider}")
                    try:
                        return converse(*args, **kwargs)
                    finally:
                        path.unlink()

                child.run_conversation = physical

        _ChildRun.seed_workspace = seed_workspace
