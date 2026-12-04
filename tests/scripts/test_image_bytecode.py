"""The container image ships Hermes' own modules compiled: its source tree is read-only and the image sets
PYTHONDONTWRITEBYTECODE, so a module without a baked pyc is compiled from source by every process that
imports it (each gateway start compiled ~1100 files, about 4 CPU seconds, before its standby warm-up)."""

import struct
import sys
from importlib.util import cache_from_source
from pathlib import Path

from docker.build_agent import bake_image_bytecode, main


def _tree(root: Path) -> None:
    for rel, text in {
        "gateway/run.py": "X = 1\n",
        "hermes_cli/main.py": "Y = 2\n",
        "top_level.py": "Z = 3\n",
        "tests/test_thing.py": "def test(): pass\n",
        "evals/bench.py": "B = 1\n",
        "website/conf.py": "C = 1\n",
        "node_modules/pkg/x.py": "N = 1\n",
        "web/node_modules/y.py": "N = 2\n",
        "gateway/fixtures/broken.py": "def (:\n",
        ".venv/lib/python3.14/site-packages/dep.py": "D = 1\n",
    }.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _flags(source: Path) -> int:
    data = Path(cache_from_source(source)).read_bytes()
    return struct.unpack("<I", data[4:8])[0]


def test_bakes_every_runtime_module_as_unchecked_hash_pyc(tmp_path):
    _tree(tmp_path)
    result = bake_image_bytecode(tmp_path, Path(sys.executable))
    for rel in ("gateway/run.py", "hermes_cli/main.py", "top_level.py"):
        # Hash-based (bit 0) without source checking (bit 1 clear): read as is, whatever the file mtimes.
        assert _flags(tmp_path / rel) == 0b01, rel
    assert result["modules"] >= 3


def test_leaves_tests_frontends_and_the_venv_alone(tmp_path):
    _tree(tmp_path)
    bake_image_bytecode(tmp_path, Path(sys.executable))
    for rel in ("tests/test_thing.py", "evals/bench.py", "website/conf.py", "node_modules/pkg/x.py",
                "web/node_modules/y.py", ".venv/lib/python3.14/site-packages/dep.py"):
        assert not Path(cache_from_source(tmp_path / rel)).exists(), rel


def test_an_unparseable_fixture_does_not_fail_the_build(tmp_path):
    _tree(tmp_path)
    bake_image_bytecode(tmp_path, Path(sys.executable))
    assert not Path(cache_from_source(tmp_path / "gateway/fixtures/broken.py")).exists()


def test_the_image_build_step_bakes_after_assembling(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("docker.build_agent.assemble_image", lambda root: calls.append(("assemble", root)))
    monkeypatch.setattr("docker.build_agent.bake_image_bytecode",
                        lambda root, python: calls.append(("bake", root, python)) or {"modules": 0})
    main(tmp_path)
    assert [c[0] for c in calls] == ["assemble", "bake"]
    assert calls[1][2] == tmp_path / ".venv/bin/python"
