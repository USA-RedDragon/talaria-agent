"""Supply the image's fixed runtime paths to the shared offline assembler."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sysconfig

from scripts.build.agent import assemble
from scripts.build.inputs import AgentInputs, RESOURCE_ENV
from pm.store import current_target

# Trees no image process imports from /opt/hermes: test and eval suites, docs and frontend sources, the venv
# (its installer already wrote its pycs) and node packages.
_SKIP_TOP = ("tests", "tests-js", "evals", "website", "docs", "web", "ui-tui", "apps", "node_modules", ".venv")
_BYTECODE_MARKER = ".hermes-image-baked-pycache"


def assemble_image(root: Path) -> None:
    (root / _BYTECODE_MARKER).unlink(missing_ok=True)
    environment = root / ".venv"
    site = Path(sysconfig.get_path("purelib", vars={"base": str(environment), "platbase": str(environment)}))
    manifest = assemble(AgentInputs(
        project=root / "pyproject.toml", code=root, repo=".", placement="fixed",
        target=current_target(), python=(environment / "bin/python").absolute(),
        site_packages=site, environment=environment, tools=root / "tools",
        pm_runtime=root / "pm-runtime", bin_dir="libexec",
        resources={name: root / name for name in RESOURCE_ENV},
        frontends={"tui": root / "ui-tui", "web": root / "hermes_cli/web_dist"},
    ), root, adjacent_bytecode_marker=_BYTECODE_MARKER)
    # Preserve the venv command paths used by s6 and the privilege-drop shim.
    for name, command in manifest["runtime"]["commands"].items():
        link = environment / "bin" / name
        link.unlink(missing_ok=True)
        link.symlink_to(f"../../{command}")


def bake_image_bytecode(root: Path, python: Path) -> dict:
    """Compile Hermes' own modules in the image with its interpreter. /opt/hermes is read-only at run time and
    the image sets PYTHONDONTWRITEBYTECODE, so without these every gateway start (and every Python process
    Hermes spawns) compiled each module it imports from source: about 1100 files and 4 CPU seconds for the
    gateway's own imports alone, more for a standby that warms what its predecessor had loaded.

    ``unchecked-hash``: the pyc is trusted without looking at the source's mtime, which the image layers do not
    keep stable. A file that does not parse (a deliberately broken test fixture) gets no pyc and fails nothing."""
    root = Path(root)
    skip = "|".join(f"/{name}(/|$)" for name in _SKIP_TOP)
    pattern = rf"^{_escape(str(root))}({skip})|/node_modules/"
    # compileall exits non-zero when a file does not parse; that is reported, not fatal: coverage is checked below.
    subprocess.run([str(python), "-I", "-m", "compileall", "-q", "-f", "-j", "0", "-x", pattern,
                    "--invalidation-mode", "unchecked-hash", str(root)],
                   check=False, timeout=30 * 60, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    from importlib.util import cache_from_source
    import re
    excluded = re.compile(pattern)
    baked, missing = 0, []
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts or excluded.search(str(path)):
            continue
        if Path(cache_from_source(path)).exists():
            baked += 1
            continue
        try:
            compile(path.read_bytes(), str(path), "exec")
        except (SyntaxError, ValueError):
            continue
        missing.append(path)
    if missing:
        raise ValueError(f"{len(missing)} modules have no baked pyc, e.g. {missing[0]}")
    return {"modules": baked}


def _escape(text: str) -> str:
    import re
    return re.escape(text)


def main(root: Path = Path("/opt/hermes")) -> None:
    assemble_image(root)
    bake_image_bytecode(root, root / ".venv/bin/python")
    # Every gateway start reads the in-tree plugin catalog; parsing its YAML cost seconds of CPU each time.
    from hermes_cli.plugin_catalog import write_catalog_index
    write_catalog_index(root / "plugin-catalog")
    (root / _BYTECODE_MARKER).touch()


if __name__ == "__main__":
    main()
