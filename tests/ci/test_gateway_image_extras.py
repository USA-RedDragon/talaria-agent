"""Gateway providers that must work without runtime package installation."""

import shlex
from itertools import pairwise
from pathlib import Path


def test_gateway_image_bakes_firecrawl_into_recorded_environment():
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text()
    commands = dockerfile.replace("\\\n", " ").splitlines()
    build = next(line for line in commands if line.startswith("RUN python3 -m pm.build_env "))
    args = shlex.split(build)
    assert "--record-selection" in args
    assert ("--extra", "firecrawl") in pairwise(args)
