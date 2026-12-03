"""Try subscription voice with synthetic Discord input and capture the spoken reply."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import shutil
import wave

import numpy as np

from gem_voice.agy_call import open_agy_call
from gem_voice.audio import OpusDecoder, OpusEncoder


async def probe(workspace: Path, speech: bytes, destination: Path) -> None:
    async with open_agy_call(workspace) as audio:
        encoder, decoder = OpusEncoder(), OpusDecoder()

        async def send() -> None:
            for i in range(0, len(speech), 1920):
                await audio.send_opus(encoder.encode(speech[i:i + 1920].ljust(1920, b"\0")))
                await asyncio.sleep(0.02)

        async def receive() -> bytes:
            frames = bytearray()
            voiced = quiet = 0
            while True:
                try:
                    frame = decoder.decode(await asyncio.wait_for(audio.receive_opus(), 1.2 if voiced >= 4 else None))
                except TimeoutError:
                    return bytes(frames)
                loud = np.max(np.abs(np.frombuffer(frame, dtype="<i2").astype(int))) > 200
                if loud:
                    voiced += 1
                    quiet = 0
                else:
                    quiet += 1
                if voiced:
                    frames.extend(frame)
                if voiced >= 4 and quiet >= 50:
                    return bytes(frames)

        async with asyncio.timeout(35), asyncio.TaskGroup() as group:
            group.create_task(send())
            reply = group.create_task(receive())
        with destination.open("xb") as raw, wave.open(raw, "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            wav.writeframes(reply.result())
        print("Received audio from the Antigravity speaker. Inspect the WAV for the requested reply.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Existing trusted test workspace.")
    parser.add_argument("--speech", type=Path, required=True, help="Synthetic 48 kHz mono s16le utterance.")
    parser.add_argument("--reply", type=Path, required=True, help="New WAV file for the reply.")
    args = parser.parse_args()
    missing = [x for x in ("agy", "tmux", "pulseaudio", "pacat", "parec", "pactl") if not shutil.which(x)]
    if missing:
        parser.exit(2, "Missing programs: " + ", ".join(missing) + "\n")
    if not args.workspace.is_dir() or args.reply.exists():
        parser.error("A workspace directory and unused reply path are required.")
    speech = args.speech.read_bytes()
    if not 0 < len(speech) <= 48000 * 2 * 15 or len(speech) % 2:
        parser.error("Supply up to 15 seconds of signed 16-bit mono PCM.")
    try:
        asyncio.run(probe(args.workspace.resolve(), speech, args.reply))
    except TimeoutError:
        parser.exit(1, "Antigravity voice session timed out.\n")
    except RuntimeError as exc:
        parser.exit(1, f"Antigravity voice unavailable: {exc}\n")


if __name__ == "__main__":
    main()
