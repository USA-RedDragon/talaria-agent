from agent.phase_cpu import phase


def execute_environment(env, command, *, backend=None, **kwargs):
    if (backend if backend is not None else getattr(env, "env_type", None)) == "device":
        with phase("device.exec"):
            return env.execute(command, **kwargs)
    return env.execute(command, **kwargs)
