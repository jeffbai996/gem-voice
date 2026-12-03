import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
import os
import shutil

import numpy as np
import pytest

from gem_voice.agy_audio import open_agy_audio
from gem_voice.audio import OpusDecoder, OpusEncoder

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("pulseaudio", "pactl", "pacat")),
    reason="requires PulseAudio server and command-line clients",
)


def tone(hz: int) -> bytes:
    samples = np.arange(960) * (2 * np.pi * hz / 48000)
    return (np.sin(samples) * 9000).astype("<i2").tobytes()


def peak(frame: bytes) -> int:
    samples = np.frombuffer(frame, dtype="<i2")
    if np.max(np.abs(samples.astype(int))) < 500:
        return 0
    return int(np.argmax(np.abs(np.fft.rfft(samples))) * 48000 / samples.size)


async def stop_client(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.kill()
    await process.communicate()


@pytest.mark.asyncio
async def test_discord_and_cli_receive_only_the_other_speaker_and_cleanup_on_error():
    async with asyncio.timeout(15):
        with pytest.raises(RuntimeError, match="simulated disconnect"):
            async with open_agy_audio() as bridge, AsyncExitStack() as clients:
                socket = Path(bridge.audio_env["PULSE_SERVER"].removeprefix("unix:"))
                options = ["--raw", "--rate=48000", "--channels=1", "--format=s16le",
                           "--latency-msec=40", "--process-time-msec=20"]
                mic = await asyncio.create_subprocess_exec(
                    "pacat", "--record", *options, env={**os.environ, **bridge.audio_env},
                    stdout=asyncio.subprocess.PIPE)
                clients.push_async_callback(stop_client, mic)
                speaker = await asyncio.create_subprocess_exec(
                    "pacat", "--playback", *options, env={**os.environ, **bridge.audio_env},
                    stdin=asyncio.subprocess.PIPE)
                clients.push_async_callback(stop_client, speaker)
                encoder, decoder = OpusEncoder(), OpusDecoder()

                async def send_both():
                    while True:
                        await bridge.send_opus(encoder.encode(tone(500)))
                        speaker.stdin.write(tone(1250))
                        await speaker.stdin.drain()
                        await asyncio.sleep(0.02)

                async def hear_cli():
                    while True:
                        frame = decoder.decode(await bridge.receive_opus())
                        if peak(frame) == 1250:
                            return

                async def hear_member():
                    while True:
                        if peak(await mic.stdout.readexactly(1920)) == 500:
                            return

                sender = asyncio.create_task(send_both())
                try:
                    await asyncio.gather(hear_cli(), hear_member())
                finally:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
                raise RuntimeError("simulated disconnect")
        assert not socket.parent.exists()
