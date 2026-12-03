"""Per-call virtual microphone and speaker for interactive Antigravity voice."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from gem_voice.audio import OpusDecoder, OpusEncoder


@dataclass
class AgyAudio:
    """Discord writes the member's Opus and reads the agent's Opus."""

    audio_env: dict[str, str]
    _member: asyncio.StreamWriter
    _agent: asyncio.StreamReader
    _encoder: OpusEncoder = field(default_factory=OpusEncoder)
    _decoder: OpusDecoder = field(default_factory=OpusDecoder)

    async def send_opus(self, packet: bytes) -> None:
        self._member.write(self._decoder.decode(packet))
        await self._member.drain()

    async def receive_opus(self) -> bytes:
        pcm = await self._agent.readexactly(2 * OpusEncoder.SAMPLES_PER_FRAME)
        return self._encoder.encode(pcm)


async def _stop(child: asyncio.subprocess.Process) -> None:
    if child.returncode is None:
        try:
            child.terminate()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(child.communicate(), timeout=2)
    except TimeoutError:
        if child.returncode is None:
            child.kill()
        await child.communicate()


@asynccontextmanager
async def open_agy_audio() -> AsyncIterator[AgyAudio]:
    """Give one CLI its own audio devices, isolated from desktop and other calls."""
    async with AsyncExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="gem-audio-", dir="/tmp")))
        overrides = {
            "PULSE_SERVER": f"unix:{root}/audio.sock",
            "PULSE_SOURCE": "member.monitor",
            "PULSE_SINK": "agent",
            "PULSE_COOKIE": str(root / "cookie"),
            "PULSE_STATE_PATH": str(root),
            "PULSE_RUNTIME_PATH": str(root),
        }
        env = {**os.environ, **overrides}
        config = root / "devices.pa"
        config.write_text(
            f"load-module module-native-protocol-unix socket={root}/audio.sock auth-anonymous=1\n"
            "load-module module-null-sink sink_name=member rate=48000 channels=1\n"
            "load-module module-null-sink sink_name=agent rate=48000 channels=1\n"
            "set-default-source member.monitor\nset-default-sink agent\n"
        )
        server_env = {
            **env,
            "XDG_RUNTIME_DIR": str(root),
            "DBUS_SESSION_BUS_ADDRESS": f"unix:path={root}/bus",
        }
        for key in ("PULSE_SERVER", "PULSE_SOURCE", "PULSE_SINK"):
            server_env.pop(key)
        server = await asyncio.create_subprocess_exec(
            "pulseaudio", "--daemonize=no", "--use-pid-file=no", "--exit-idle-time=-1",
            "-n", "-F", str(config), f"--log-target=file:{root}/server.log", env=server_env,
        )
        stack.push_async_callback(_stop, server)

        async with asyncio.timeout(5):
            while True:
                if server.returncode is not None:
                    log = root / "server.log"
                    detail = log.read_text(errors="replace").splitlines()[-1:] if log.exists() else []
                    raise RuntimeError(f"private audio server exited with status {server.returncode}: "
                                       + " ".join(detail))
                if (root / "audio.sock").exists():
                    probe = await asyncio.create_subprocess_exec(
                        "pactl", "list", "short", "sources", env=env,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    )
                    try:
                        devices, _ = await probe.communicate()
                    finally:
                        await _stop(probe)
                    names = {row.split()[1] for row in devices.splitlines() if len(row.split()) >= 2}
                    if {b"agent.monitor", b"member.monitor"} <= names:
                        break
                await asyncio.sleep(0.05)

        pcm = ["--raw", "--rate=48000", "--channels=1", "--format=s16le",
               "--latency-msec=40", "--process-time-msec=20"]
        member = await asyncio.create_subprocess_exec(
            "pacat", "--playback", "--device=member", *pcm,
            env=env, stdin=asyncio.subprocess.PIPE,
        )
        stack.push_async_callback(_stop, member)
        agent = await asyncio.create_subprocess_exec(
            "pacat", "--record", "--device=agent.monitor", *pcm,
            env=env, stdout=asyncio.subprocess.PIPE,
        )
        stack.push_async_callback(_stop, agent)
        assert member.stdin is not None and agent.stdout is not None
        yield AgyAudio(overrides, member.stdin, agent.stdout)
