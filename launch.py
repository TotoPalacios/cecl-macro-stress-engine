"""One-command launcher for the local CECL & IFRS 9 Liquid Glass Streamlit dashboard.

Usage:
    python launch.py
    python launch.py --server.headless true
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _pick_python(repo_root: Path) -> str:
    """Prefer the repo's local .venv interpreter if available."""
    candidates = [
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    app_path = repo_root / "src" / "cecl_macro_stress_engine" / "dashboard" / "app.py"
    python_exe = _pick_python(repo_root)
    cmd = [python_exe, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]]
    return subprocess.call(cmd, cwd=str(repo_root))


if __name__ == "__main__":
    raise SystemExit(main())
