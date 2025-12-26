from __future__ import annotations

import subprocess
from typing import Optional


def get_git_commit_id() -> Optional[str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        return commit
    except Exception:
        return None
