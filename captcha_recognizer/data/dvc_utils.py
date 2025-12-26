from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional


def _try_dvc_python_repro(stage: str) -> bool:
    try:
        from dvc.repo import Repo  # type: ignore

        Repo(Path(".")).reproduce(stage)
        return True
    except Exception:
        return False


def _try_dvc_python_pull(targets: Optional[List[str]] = None) -> bool:
    try:
        from dvc.repo import Repo  # type: ignore

        Repo(Path(".")).pull(targets=targets)
        return True
    except Exception:
        return False


def ensure_data_available(raw_dir: Path) -> None:
    # 1) If data already exists, do nothing.
    if raw_dir.exists() and any(raw_dir.glob("*.png")):
        return

    # 2) Try DVC pull (if remote configured)
    pulled = _try_dvc_python_pull(targets=[str(raw_dir)])
    if pulled and raw_dir.exists() and any(raw_dir.glob("*.png")):
        return

    # 3) Reproduce download stage (no remote required)
    reproduced = _try_dvc_python_repro("get_data")
    if reproduced and raw_dir.exists() and any(raw_dir.glob("*.png")):
        return

    # 4) Last resort: CLI
    try:
        subprocess.run(["dvc", "pull", str(raw_dir)], check=False)
        if raw_dir.exists() and any(raw_dir.glob("*.png")):
            return
    except Exception:
        pass

    subprocess.run(["dvc", "repro", "get_data"], check=True)
