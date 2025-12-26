from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    # Assumes package is installed from repo checkout
    return Path(__file__).resolve().parents[2]


def default_artifacts_dir() -> Path:
    return repo_root() / "artifacts"


def default_plots_dir() -> Path:
    return repo_root() / "plots"
