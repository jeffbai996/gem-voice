"""Discord Opus, PCM conversion and resampling tests."""
from pathlib import Path

import numpy as np

from gem_voice.audio import (
    resample_pcm16,
    mono_to_stereo,
    stereo_to_mono,
    OpusEncoder,
    OpusDecoder,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _read_pcm(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


# --- Resample -----------------------------------------------------------

def test_resample_16k_to_48k_length():
    samples = np.zeros(16000, dtype=np.int16).tobytes()
    out = resample_pcm16(samples, src_rate=16000, dst_rate=48000)
    assert len(out) == 48000 * 2


def test_resample_48k_to_16k_length():
    samples = np.zeros(48000, dtype=np.int16).tobytes()
    out = resample_pcm16(samples, src_rate=48000, dst_rate=16000)
    assert len(out) == 16000 * 2


def test_resample_24k_to_48k_length():
    samples = np.zeros(24000, dtype=np.int16).tobytes()
    out = resample_pcm16(samples, src_rate=24000, dst_rate=48000)
    assert len(out) == 48000 * 2


def test_resample_identity():
    src = np.arange(1000, dtype=np.int16).tobytes()
    out = resample_pcm16(src, src_rate=16000, dst_rate=16000)
    assert out == src


def test_resample_sine_preserves_signal():
    """440Hz sine resampled 16k→48k→16k preserves an audible signal."""
    sine = _read_pcm("sine_440hz_16k_1s.pcm")
    up = resample_pcm16(sine, src_rate=16000, dst_rate=48000)
    down = resample_pcm16(up, src_rate=48000, dst_rate=16000)
    assert len(down) == len(sine)
    assert np.max(np.abs(np.frombuffer(down[:640], dtype=np.int16))) > 500


# --- Mono <-> Stereo ----------------------------------------------------

def test_mono_to_stereo_doubles_bytes():
    mono = np.array([1, 2, 3], dtype=np.int16).tobytes()
    stereo = mono_to_stereo(mono)
    assert len(stereo) == len(mono) * 2
    # Each mono sample duplicated into L+R
    arr = np.frombuffer(stereo, dtype=np.int16)
    assert list(arr) == [1, 1, 2, 2, 3, 3]


def test_stereo_to_mono_halves_bytes():
    stereo = np.array([10, 20, 30, 40], dtype=np.int16).tobytes()
    mono = stereo_to_mono(stereo)
    assert len(mono) == len(stereo) // 2
    # Average of L+R per sample pair
    arr = np.frombuffer(mono, dtype=np.int16)
    assert list(arr) == [15, 35]


# --- Opus codec round-trip ----------------------------------------------

def test_opus_roundtrip_mono_48k():
    """Encode 20ms of 48kHz mono sine, decode it back, verify the decoded signal is audible.

    discord.opus is fixed at 48kHz stereo internally. Our wrapper upmixes
    mono→stereo before encode and downmixes stereo→mono after decode.
    """
    sine_16k = _read_pcm("sine_440hz_16k_1s.pcm")
    sine_48k = resample_pcm16(sine_16k, src_rate=16000, dst_rate=48000)
    frame_48k_mono = sine_48k[:1920]  # 20ms at 48kHz int16 mono

    encoder = OpusEncoder()
    decoder = OpusDecoder()

    opus_bytes = encoder.encode(frame_48k_mono)
    assert isinstance(opus_bytes, bytes)
    assert len(opus_bytes) > 0
    assert len(opus_bytes) < len(frame_48k_mono)  # Opus compresses

    decoded_mono = decoder.decode(opus_bytes)
    assert len(decoded_mono) == len(frame_48k_mono)

    decoded_16k = resample_pcm16(decoded_mono, src_rate=48000, dst_rate=16000)
    assert np.max(np.abs(np.frombuffer(decoded_16k[:640], dtype=np.int16))) > 500


def test_opus_decode_invalid_returns_frame_not_crash():
    """Garbage input → bytes back, no crash.

    discord.opus.Decoder is forgiving — invalid packets get decoded as
    silence-or-noise at the libopus layer, returning a full stereo frame.
    Our wrapper downmixes to mono, so we expect 960 bytes (20ms @ 48kHz).
    """
    decoder = OpusDecoder()
    result = decoder.decode(b"\x00\x01\x02")
    assert isinstance(result, bytes)
    assert len(result) == 960  # 480 mono samples * 2 bytes (int16)
