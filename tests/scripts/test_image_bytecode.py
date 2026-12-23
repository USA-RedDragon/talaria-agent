"""The container image ships Hermes' own modules compiled: its source tree is read-only and the image sets
PYTHONDONTWRITEBYTECODE, so a module without a baked pyc is compiled from source by every process that
imports it (each gateway start compiled ~1100 files, about 4 CPU seconds, before its standby warm-up)."""

import json
import os
import py_compile
import struct
import subprocess
import sys
import sysconfig
from importlib.util import cache_from_source
from pathlib import Path

import pytest

from docker.build_agent import assemble_image, bake_image_bytecode, main
from pm.store import current_target
from scripts.build.inputs import RESOURCE_ENV
from scripts.build.launchers import write_launchers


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


@pytest.fixture
def image(tmp_path):
    root = tmp_path / "image payload"
    venv = root / ".venv"
    python = venv / "bin/python"
    site = Path(sysconfig.get_path("purelib", vars={"base": str(venv), "platbase": str(venv)}))
    for path in (python.parent, site, root / "tools", root / "pm-runtime", root / "ui-tui/dist",
                 root / "hermes_cli/web_dist", root / "plugin-catalog", *(root / name for name in RESOURCE_ENV)):
        path.mkdir(parents=True, exist_ok=True)
    python.symlink_to(sys._base_executable)
    for rel, text in {
        "pyproject.toml": '[project]\nname="image-fixture"\nversion="1"\n[project.scripts]\nhermes="image_entry:main"\n',
        "pm-runtime/pm-runtime.json": json.dumps({"python": "../.venv/bin/python", "sitePackages": str(site)}),
        "ui-tui/dist/entry.js": "",
        "ui-tui/package.json": "{}",
        "hermes_cli/web_dist/index.html": "",
        "image_probe.py": "VALUE = 'baked'\n",
        "image_entry.py": (
            "import json, sys\nfrom image_probe import VALUE\nfrom image_dep import DEP\n"
            "def main():\n print(json.dumps([VALUE, DEP, sys.pycache_prefix, sys.dont_write_bytecode]))\n"
            "if __name__ == '__main__':\n main()\n"
        ),
    }.items():
        (root / rel).write_text(text, encoding="utf-8")
    dep = site / "image_dep.py"
    dep.write_text("DEP = 'baked'\n", encoding="utf-8")
    return root, dep


def _run_launcher(launcher, args, tmp_path, **override):
    result = subprocess.run(
        [str(launcher), *args], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
             "XDG_CACHE_HOME": str(tmp_path / "cache"), "PYTHONDONTWRITEBYTECODE": "1", **override},
    )
    return json.loads(result.stdout)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("args", [(), ("--run-module", "image_entry")], ids=["console", "run-module"])
def test_baked_image_launcher_reads_adjacent_bytecode(image, args, tmp_path):
    root, dep = image
    # The image's venv installer precompiles dependencies separately from the app bake.
    py_compile.compile(str(dep), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    main(root)

    # Distinct source values prove which bytes ran; __cached__ alone names a path even on a miss.
    source = root / "image_probe.py"
    mtime = source.stat().st_mtime + 86400
    source.write_text("VALUE = 'fresh'\n", encoding="utf-8")
    os.utime(source, (mtime, mtime))
    stat = dep.stat()
    dep.write_text("DEP = 'fresh'\n", encoding="utf-8")
    os.utime(dep, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    launcher = root / ".venv/bin/hermes"
    assert _run_launcher(launcher, args, tmp_path) == ["baked", "baked", None, True]
    explicit = tmp_path / "explicit cache"
    assert _run_launcher(launcher, args, tmp_path, PYTHONPYCACHEPREFIX=str(explicit)) == [
        "fresh", "fresh", str(explicit), True,
    ]
    assert not explicit.exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.platforms("linux")
def test_unbaked_image_launcher_keeps_user_cache_default(image, tmp_path):
    root, _ = image
    launcher = root / ".venv/bin/hermes"
    expected = ["baked", "baked", str(tmp_path / "cache/hermes-pycache"), True]
    assemble_image(root)
    assert _run_launcher(launcher, (), tmp_path) == expected
    main(root)
    # Reassembly must revoke a previous bake before the replacement bake succeeds.
    assemble_image(root)
    assert _run_launcher(launcher, (), tmp_path) == expected


@pytest.mark.platforms("linux")
def test_generic_posix_launcher_keeps_user_cache_default(image, tmp_path):
    root, dep = image
    main(root)
    # A non-image caller of the shared renderer does not opt into Docker's cache policy.
    commands = write_launchers(root, {"bundle": "image_entry:main"}, python=".venv/bin/python", repo=".",
                               site=dep.parent.relative_to(root).as_posix(), target=current_target())
    assert _run_launcher(root / commands["bundle"], (), tmp_path) == [
        "baked", "baked", str(tmp_path / "cache/hermes-pycache"), True,
    ]
