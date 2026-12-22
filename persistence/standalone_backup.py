"""Physical backup dispatch for Desktop's isolated (-I -S) interpreter, even with a broken installation."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "sqlite" / "admin" / "_snapshot.py"), run_name="__main__")
