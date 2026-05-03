"""Shared utilities for the paper RAG assistant."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "mineru"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_environment() -> None:
    """Load environment variables from a local .env file when present."""
    load_dotenv(PROJECT_ROOT / ".env")


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable after loading .env."""
    load_environment()
    return os.getenv(name, default)


def ensure_dirs(paths: Iterable[Path]) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def slugify(value: str, fallback: str = "paper") -> str:
    """Create a compact filesystem/search friendly identifier."""
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value or fallback


def truncate_text(text: str, max_chars: int = 1_200) -> str:
    """Trim text for display while keeping it readable."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    """Return unique strings in their first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result
