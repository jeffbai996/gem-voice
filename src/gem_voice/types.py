"""Shared configuration and IPC data shapes."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal


SessionMode = Literal["call", "speak"]


@dataclass(frozen=True)
class Config:
    """Daemon-wide configuration, loaded once at startup."""

    agy_voice_workspace: Path
    log_level: str = "INFO"
    ipc_socket_path: str | None = None
    memory_store_url: str | None = None
    memory_store_timeout_s: float = 2.0
    idle_timeout_s: float = 300
    hard_max_s: float = 1800


@dataclass(frozen=True)
class Persona:
    """Per-session persona supplied by the parent."""

    name: str
    system_prompt: str
    memory_query: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not isinstance(self.system_prompt, str):
            raise ValueError("persona name and system_prompt must be strings")
        if self.memory_query is not None and not isinstance(self.memory_query, str):
            raise ValueError("persona memory_query must be a string")


@dataclass(frozen=True)
class ModelConfig:
    """Voice options from the parent. Antigravity controls call interruption."""

    voice: str | None = None
    interrupt: bool = True
    accent: str | None = None

    def __post_init__(self) -> None:
        if self.voice is not None and (not isinstance(self.voice, str) or not self.voice.strip()):
            raise ValueError("voice must be a non-empty string")
        if not isinstance(self.interrupt, bool):
            raise ValueError("interrupt must be a boolean")
        if self.accent is not None:
            if not isinstance(self.accent, str) or not self.accent.strip():
                raise ValueError("accent must be a non-empty string")
            if len(self.accent.strip()) > 64:
                raise ValueError("accent must be 64 characters or fewer")
            if any(ord(c) < 32 or ord(c) == 127 for c in self.accent):
                raise ValueError("accent must not contain control characters")


class SessionEventType(str, Enum):
    SESSION_ENDED = "session_ended"
    AUDIO_OUT = "audio_out"
    TOOL_CALL = "tool_call"
    AUDIO_FLUSH = "audio_flush"


@dataclass(frozen=True)
class SessionEvent:
    """IPC event with optional internal session and playback fences."""

    type: SessionEventType
    data: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    generation: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"event": self.type.value, **({"session_id": self.session_id} if self.session_id else {}), **self.data}


@dataclass(frozen=True)
class SessionStatus:
    """Snapshot for the IPC status command."""

    active_session: str | None
    uptime_s: int
    native_connected: bool
