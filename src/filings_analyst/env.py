"""Minimal ``.env`` reader. Values are never printed."""

from __future__ import annotations

import os
from pathlib import Path


def read_dotenv(name: str, env_file: Path = Path(".env")) -> str | None:
    """Last ``NAME=value`` in ``env_file`` (optional ``export `` prefix, surrounding quotes stripped), or None."""
    if not env_file.exists():
        return None
    found = None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            found = value.strip().strip("'\"")
    return found


def load_env_var(name: str, env_file: Path = Path(".env")) -> None:
    """Set ``os.environ[name]`` from ``env_file`` when it is unset."""
    if os.environ.get(name):
        return
    value = read_dotenv(name, env_file)
    if value is not None:
        os.environ[name] = value
