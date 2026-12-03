"""Interactive Antigravity session backed by a call's private audio devices."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import tempfile
from typing import Protocol

from gem_voice.agy_audio import AgyAudio, open_agy_audio


class TerminalCommand(Protocol):
    async def __call__(self, *args: str, ignore_failure: bool = False) -> str: ...


@asynccontextmanager
async def _terminal(workspace: Path, env: dict[str, str]) -> AsyncIterator[TerminalCommand]:
    with tempfile.TemporaryDirectory(prefix="gem-term-", dir="/tmp") as directory:
        socket = str(Path(directory) / "terminal")

        async def tmux(*args: str, ignore_failure: bool = False) -> str:
            process = await asyncio.create_subprocess_exec(
                "tmux", "-S", socket, *args, env=env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await process.communicate()
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
            if process.returncode and not ignore_failure:
                raise RuntimeError("The Antigravity terminal closed.")
            return stdout.decode(errors="replace")

        try:
            await tmux("new-session", "-d", "-s", "voice", "-x", "120", "-y", "36",
                       "-c", str(workspace), "agy", "--mode", "plan", "--sandbox")
            yield tmux
        finally:
            await tmux("kill-server", ignore_failure=True)


async def _start_voice(tmux: TerminalCommand) -> None:
    async with asyncio.timeout(30):
        while True:
            pane = await tmux("capture-pane", "-p", "-t", "voice")
            if "authorization code" in pane.lower() or "open the url below" in pane.lower():
                raise RuntimeError("Antigravity needs interactive sign-in.")
            if "trust the contents" in pane.lower():
                raise RuntimeError("Choose an existing trusted workspace.")
            if "Antigravity CLI" in pane and re.search(r"^>\s", pane, re.MULTILINE):
                break
            await asyncio.sleep(0.15)
        await tmux("send-keys", "-t", "voice", "-l", "/voice live")
        await tmux("send-keys", "-t", "voice", "Enter")
        while True:
            pane = (await tmux("capture-pane", "-p", "-t", "voice")).lower()
            if "sign-in is missing permissions" in pane:
                raise RuntimeError("Antigravity requires an updated sign-in.")
            for reason in ("live mode isn't available in this session",
                           "live mode isn’t available in this session",
                           "usage limit reached", "microphone blocked"):
                if reason in pane:
                    raise RuntimeError(reason)
            if "started voice chat" in pane or re.search(r"\blive\s+\d+:\d+", pane):
                return
            await asyncio.sleep(0.2)


@asynccontextmanager
async def open_agy_call(workspace: Path) -> AsyncIterator[AgyAudio]:
    """Open interactive subscription voice. Only admit Discord audio after CLI setup."""
    async with open_agy_audio() as audio:
        # Retain the normal login session. Parent bot secrets, API-key provider
        # overrides and nested-agent flags have no place in this voice process.
        keys = ("HOME", "USER", "LOGNAME", "PATH", "SHELL", "LANG", "LC_ALL",
                "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
                "DBUS_SESSION_BUS_ADDRESS", "SSL_CERT_FILE", "SSL_CERT_DIR")
        env = {key: os.environ[key] for key in keys if key in os.environ}
        env.update(audio.audio_env)
        env["TERM"] = "xterm-256color"
        async with _terminal(workspace, env) as tmux:
            await _start_voice(tmux)
            yield audio
