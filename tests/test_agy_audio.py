import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
import os
import shutil

import numpy as np
import pytest

from gem_voice.agy_audio import open_agy_audio
from gem_voice.audio import OpusDecoder, OpusEncoder

_REQUIRES_PULSE = pytest.mark.skipif(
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


@_REQUIRES_PULSE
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


@pytest.mark.asyncio
async def test_capture_flushes_prebuffer_and_bridges_short_pause():
    from gem_voice.agy_audio import AgyAudio, _CAPTURE_PREBUFFER_FRAMES, _CAPTURE_TAIL_FRAMES

    reader = asyncio.StreamReader()
    silent = np.zeros(OpusEncoder.SAMPLES_PER_FRAME, dtype="<i2").tobytes()
    soft = np.full(OpusEncoder.SAMPLES_PER_FRAME, 20, dtype="<i2").tobytes()
    loud = np.full(OpusEncoder.SAMPLES_PER_FRAME, 2000, dtype="<i2").tobytes()

    # Feed silence, then soft consonant attack, then loud speech, then a 15-frame (300ms) pause, then loud again.
    for _ in range(5):
        reader.feed_data(silent)
    for _ in range(_CAPTURE_PREBUFFER_FRAMES):
        reader.feed_data(soft)
    reader.feed_data(loud)
    for _ in range(15):
        reader.feed_data(silent)
    reader.feed_data(loud)
    reader.feed_eof()

    audio = AgyAudio(audio_env={}, _member=None, _agent=reader)  # type: ignore[arg-type]
    await audio.capture()

    captured = []
    while not audio._frames.empty():
        item = audio._frames.get_nowait()
        if item is not None:
            captured.append(item)

    # First frames emitted must be the pre-buffered soft consonant attack frames before the first loud frame.
    assert captured[:_CAPTURE_PREBUFFER_FRAMES] == [soft] * _CAPTURE_PREBUFFER_FRAMES
    assert captured[_CAPTURE_PREBUFFER_FRAMES] == loud
    # The 15-frame pause is shorter than _CAPTURE_TAIL_FRAMES (40 = 800ms), so all 15 silent frames + second loud frame stay intact.
    assert _CAPTURE_TAIL_FRAMES >= 40
    assert captured[_CAPTURE_PREBUFFER_FRAMES + 1 : _CAPTURE_PREBUFFER_FRAMES + 16] == [silent] * 15
    assert captured[_CAPTURE_PREBUFFER_FRAMES + 16] == loud


@pytest.mark.asyncio
async def test_send_opus_drops_malformed_packet_without_ending_call():
    from gem_voice.agy_audio import AgyAudio

    class FakeMemberWriter:
        def __init__(self):
            self.chunks: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.chunks.append(data)

        async def drain(self) -> None:
            pass

    writer = FakeMemberWriter()
    audio = AgyAudio(audio_env={}, _member=writer, _agent=asyncio.StreamReader())  # type: ignore[arg-type]
    encoder = OpusEncoder()
    valid_packet = encoder.encode(tone(500))

    # Truncated/corrupt UDP Opus packet must be dropped instead of crashing the call.
    await audio.send_opus(b"\xff\xfe\xfd")
    assert writer.chunks == []

    # Subsequent valid packets continue flowing normally.
    await audio.send_opus(valid_packet)
    assert len(writer.chunks) == 1
    assert len(writer.chunks[0]) == 2 * OpusEncoder.SAMPLES_PER_FRAME
