import os

from agent.delegation_provider import DelegationProvider


class Routes(DelegationProvider):
    name = "load40"

    def route_task(self, task, config):
        if os.environ.get("LOAD40_LIVE_PROVIDERS"):
            if task["index"] % 10 == 5:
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

        _ChildRun.seed_workspace = seed_workspace
