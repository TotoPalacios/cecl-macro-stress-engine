"""console entry point to launch the local Streamlit dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """launch the CECL & IFRS 9 Streamlit dashboard using the active Python interpreter."""
    app_path = Path(__file__).resolve().with_name("app.py")
    extra_args = sys.argv[1:] if argv is None else argv
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), *extra_args]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
