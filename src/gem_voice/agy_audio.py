"""Per-call virtual microphone and speaker for interactive Antigravity voice."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
import logging
import os
import time

from discord.opus import OpusError
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from gem_voice.audio import OpusDecoder, OpusEncoder

log = logging.getLogger(__name__)

_CAPTURE_PREBUFFER_FRAMES = 3
_CAPTURE_TAIL_FRAMES = 40
_FRAME_QUEUE_SIZE = 200


@dataclass
class AgyAudio:
    """Discord writes the member's Opus and reads the agent's Opus."""

    audio_env: dict[str, str]
    _member: asyncio.StreamWriter
    _agent: asyncio.StreamReader
    _frames: asyncio.Queue[bytes | None] = field(default_factory=lambda: asyncio.Queue(_FRAME_QUEUE_SIZE))
    _ended: str = ""
    last_voice_at: float = 0.0
    _decode_errors: int = 0
    _tail: int = 0
    _prebuffer: deque[bytes] = field(default_factory=lambda: deque(maxlen=_CAPTURE_PREBUFFER_FRAMES))
    _capture_enabled: bool = True
    _encoder: OpusEncoder = field(default_factory=OpusEncoder)
    _decoder: OpusDecoder = field(default_factory=OpusDecoder)

    def _enqueue_frame(self, frame: bytes) -> None:
        if self._frames.full():
            self._frames.get_nowait()
        self._frames.put_nowait(frame)

    async def send_opus(self, packet: bytes) -> None:
        if self._ended:
            raise RuntimeError(self._ended)
        try:
            pcm = self._decoder.decode(packet)
        except (OpusError, ValueError):
            self._decode_errors += 1
            if self._decode_errors == 1 or self._decode_errors % 100 == 0:
                log.warning("opus_decode_error_drop", extra={"dropped_total": self._decode_errors})
            return
        self._member.write(pcm)
        await self._member.drain()

    async def receive_opus(self) -> bytes:
        if self._ended:
            raise RuntimeError(self._ended)
        frame = await self._frames.get()
        if frame is None:
            raise RuntimeError(self._ended)
        return self._encoder.encode(frame)

    def set_capture_enabled(self, enabled: bool) -> None:
        self._capture_enabled = enabled
        if not enabled:
            self.clear_frames()

    def clear_frames(self) -> None:
        self._tail = 0
        self._prebuffer.clear()
        ended_sentinel = False
        while not self._frames.empty():
            if self._frames.get_nowait() is None:
                ended_sentinel = True
        if ended_sentinel:
            self._frames.put_nowait(None)

    def end(self, reason: str) -> None:
        self._ended = reason
        if self._frames.full():
            self._frames.get_nowait()
        self._frames.put_nowait(None)

    async def capture(self) -> None:
        try:
            while True:
                frame = await self._agent.readexactly(2 * OpusEncoder.SAMPLES_PER_FRAME)
                if not self._capture_enabled:
                    # Keep draining pacat between warm turns so PulseAudio buffers
                    # never back up, while discarding idle/residual frames.
                    self._tail = 0
                    self._prebuffer.clear()
                    continue
                samples = np.frombuffer(frame, dtype="<i2")
                if samples.max() > 32 or samples.min() < -32:
                    if self._tail == 0 and self._prebuffer:
                        for buffered in self._prebuffer:
                            self._enqueue_frame(buffered)
                        self._prebuffer.clear()
                    self.last_voice_at = time.monotonic()
                    self._tail = _CAPTURE_TAIL_FRAMES
                elif self._tail:
                    self._tail -= 1
                else:
                    self._prebuffer.append(frame)
                    continue
                self._enqueue_frame(frame)
        except (asyncio.IncompleteReadError, OSError):
            self.end("The private voice speaker disconnected.")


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
            try:
                child.kill()
            except ProcessLookupError:
                pass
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
               "--latency-msec=20", "--process-time-msec=10"]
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
        audio = AgyAudio(overrides, member.stdin, agent.stdout)
        capture = asyncio.create_task(audio.capture())
        try:
            yield audio
        finally:
            capture.cancel()
            with suppress(asyncio.CancelledError):
                await capture
