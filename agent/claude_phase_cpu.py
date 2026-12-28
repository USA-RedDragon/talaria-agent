from agent import phase_cpu

_PHASES = {
    "claude-pool": ("provider.send.claude_pool", "provider.receive.claude_pool"),
    "claude-subscription-directsdk-experimental": (
        "provider.send.claude_directsdk",
        "provider.receive.claude_directsdk",
    ),
}


def send(provider, create, /, *args, **kwargs):
    labels = _PHASES.get(provider) if phase_cpu.enabled() else None
    if labels is None:
        return create(*args, **kwargs)
    with phase_cpu.phase(labels[0]):
        return create(*args, **kwargs)


def receive_options(provider):
    labels = _PHASES.get(provider) if phase_cpu.enabled() else None
    return {"provider_receive_phase": labels[1]} if labels is not None else {}
