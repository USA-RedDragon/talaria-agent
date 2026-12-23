"""Run the disposable Kanban PR acceptance probe."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    probe = Path(__file__)
    run_path(probe.resolve().parents[1] / "tests/persistence_sqlite/kanban/probes" / probe.name, run_name="__main__")
