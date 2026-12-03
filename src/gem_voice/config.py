"""Load daemon configuration from the environment."""
from __future__ import annotations

import math
import os
from pathlib import Path

from dotenv import load_dotenv

from gem_voice.types import Config


class ConfigError(Exception):
    """Raised when config is missing or malformed."""


def _positive_seconds(key: str, default: float) -> float:
    raw = os.getenv(key)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ConfigError(f"{key} must be a positive number of seconds") from e
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{key} must be a positive number of seconds")
    return value


def load_config() -> Config:
    load_dotenv()

    workspace = os.getenv("AGY_VOICE_WORKSPACE")
    if not workspace or not workspace.strip():
        raise ConfigError("AGY_VOICE_WORKSPACE not set in environment")
    try:
        path = Path(workspace).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as e:
        raise ConfigError("AGY_VOICE_WORKSPACE must be an existing directory") from e
    if not path.is_dir():
        raise ConfigError("AGY_VOICE_WORKSPACE must be an existing directory")

    home = os.getenv("AGY_VOICE_HOME")
    if not home or not Path(home).is_dir():
        raise ConfigError("AGY_VOICE_HOME must be a dedicated profile directory")
    profile = Path(home).resolve()
    if not path.is_relative_to(profile) or path == profile:
        raise ConfigError("AGY_VOICE_WORKSPACE must be inside AGY_VOICE_HOME")

    return Config(
        agy_voice_workspace=path,
        log_level=os.getenv("LOG_LEVEL") or "INFO",
        ipc_socket_path=os.getenv("IPC_SOCKET_PATH") or None,
        memory_store_url=os.getenv("MEMORY_STORE_URL") or None,
        memory_store_timeout_s=_positive_seconds("MEMORY_STORE_TIMEOUT_S", 2.0),
        idle_timeout_s=_positive_seconds("GEM_VOICE_IDLE_TIMEOUT_S", 300),
        hard_max_s=_positive_seconds("GEM_VOICE_MAX_DURATION_S", 1800),
    )
