"""Locked contract: gem_voice voice_tool_server rejects bad JSON with 400 and agy_audio._stop handles kill race."""
from __future__ import annotations

import asyncio

import aiohttp

from gem_voice.agy_audio import _stop
from gem_voice.agy_tools import voice_tool_server


def test_voice_tool_server_returns_400_for_malformed_json_and_bad_utf8():
    async def _run() -> list[int]:
        async def dispatch(name: str, args: dict) -> dict:
            return {"result": "ok"}

        tools = [{"name": "ping_tool", "description": "test"}]
        statuses: list[int] = []
        async with voice_tool_server(tools, dispatch) as cfg:
            voice = cfg["mcpServers"]["voice"]
            headers = {
                "Authorization": voice["headers"]["Authorization"],
                "Content-Type": "application/json",
            }
            async with aiohttp.ClientSession() as session:
                for raw in (b"{not-valid-json", b"\xff\xfe"):
                    async with session.post(voice["serverUrl"], data=raw, headers=headers) as resp:
                        statuses.append(resp.status)
        return statuses

    assert asyncio.run(_run()) == [400, 400]


def test_agy_audio_stop_ignores_process_lookup_error_on_kill_race():
    class _RacyChild:
        def __init__(self) -> None:
            self.returncode = None
            self.calls = 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            raise ProcessLookupError("process exited between timeout and kill")

        async def communicate(self):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError()
            self.returncode = 0
            return b"", b""

    child = _RacyChild()
    asyncio.run(_stop(child))
    assert child.calls == 2
