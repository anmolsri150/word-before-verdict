"""Minimal .env loader (no extra dependency). Existing environment variables win."""
from __future__ import annotations

import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
KNOWN_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_COMPAT_API_KEY",
              "OPENROUTER_API_KEY")


def read_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


def load_env(path: Path = ENV_PATH) -> None:
    for k, v in read_env_file(path).items():
        if v and not os.environ.get(k):
            os.environ[k] = v


def save_key(name: str, value: str, path: Path = ENV_PATH) -> None:
    """Write/replace one key in .env and apply it to this process."""
    if name not in KNOWN_KEYS:
        raise ValueError(f"unknown key {name}")
    lines = path.read_text().splitlines() if path.exists() else []
    lines = [ln for ln in lines if not ln.strip().startswith(f"{name}=")]
    lines.append(f"{name}={value}")
    path.write_text("\n".join(lines) + "\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    os.environ[name] = value
