import asyncio

import pytest

from gem_voice.agy_call import _start_voice


@pytest.mark.asyncio
@pytest.mark.parametrize("response,expected", [
    ("Started voice chat", None),
    ("Live mode isn't available in this session.", "available in this session"),
    ("Usage limit reached", "usage limit reached"),
    ("Your sign-in is missing permissions that are now required.", "sign-in"),
])
async def test_voice_starts_only_on_confirmation(response, expected):
    panes = iter(["Antigravity CLI\n> Ready", response])
    commands = []

    async def tmux(*args, ignore_failure=False):
        if args[0] == "capture-pane":
            return next(panes)
        commands.append(args)
        return ""

    async with asyncio.timeout(2):
        if expected:
            with pytest.raises(RuntimeError, match=expected):
                await _start_voice(tmux)
        else:
            await _start_voice(tmux)
    assert commands == [
        ("send-keys", "-t", "voice", "-l", "/voice live"),
        ("send-keys", "-t", "voice", "Enter"),
    ]


@pytest.mark.asyncio
async def test_cli_never_receives_a_voice_command_at_a_consent_prompt():
    async def tmux(*args, ignore_failure=False):
        assert args[0] == "capture-pane"
        return "Antigravity CLI\nDo you trust the contents of this project?\n> Yes"

    with pytest.raises(RuntimeError, match="trusted workspace"):
        await _start_voice(tmux)


def test_read_aloud_requires_the_written_passage_from_the_current_turn(tmp_path):
    import json
    from gem_voice.agy_call import _written_passage
    path = tmp_path / "transcript.jsonl"
    rows = [
        {"type": "PLANNER_RESPONSE", "content": "old acknowledgement"},
        {"type": "USER_INPUT", "content": "Request unique-token."},
        {"type": "PLANNER_RESPONSE", "content": "Silver otters swim before sunrise.", "status": "DONE"},
        {"type": "USER_INPUT", "content": "Request second-token."},
        {"type": "PLANNER_RESPONSE", "content": "Warm cedar dries after rain.", "status": "DONE"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + '\n{"partial":')
    assert _written_passage(path, "unique-token") == "Silver otters swim before sunrise."
    assert _written_passage(path, "second-token") == "Warm cedar dries after rain."
    assert _written_passage(path, "different-token") is None


@pytest.mark.asyncio
async def test_warm_voice_start_ignores_stale_scrollback_until_active_live_bar():
    panes = iter([
        "Started voice chat\n> old turn\n\n  old reply\n>",
        "Started voice chat\n> old turn\n\n  old reply\n● Live 00:00 · listening",
    ])
    commands = []

    async def tmux(*args, ignore_failure=False):
        if args[0] == "capture-pane":
            return next(panes)
        commands.append(args)
        return ""

    async with asyncio.timeout(2):
        await _start_voice(tmux, ready=True, require_active_status=True)
    assert commands == [
        ("send-keys", "-t", "voice", "-l", "/voice live"),
        ("send-keys", "-t", "voice", "Enter"),
    ]


@pytest.mark.asyncio
async def test_stop_voice_waits_until_live_indicator_clears():
    from gem_voice.agy_call import _stop_voice
    panes = iter([
        "● Live 00:12 · listening\n>",
        "Stopped voice chat · 00:12\n> ",
    ])
    commands = []

    async def tmux(*args, ignore_failure=False, data=None):
        if args[0] == "capture-pane":
            return next(panes)
        commands.append((args, data))
        return ""

    async with asyncio.timeout(2):
        await _stop_voice(tmux)
    assert any(data == b"/voice stop" for _, data in commands)


def test_current_live_section_slices_after_latest_voice_start():
    from gem_voice.agy_call import _current_live_section
    pane = (
        "🎤 Started voice chat\n> Read your last reply.\n\n  First passage.\n"
        "🎤 Stopped voice chat\n"
        "🎤 Started voice chat\n> Read your last reply.\n\n"
    )
    current = _current_live_section(pane)
    assert "First passage." not in current
    assert "> Read your last reply." in current


def test_speak_cli_args_pin_fast_model_while_call_keeps_default(tmp_path):
    from gem_voice.agy_call import SPEAK_EFFORT, SPEAK_MODE, SPEAK_MODEL, _cli_args
    call_args = _cli_args(tmp_path, {"permissions": {}}, model=None, effort=None)
    assert call_args[call_args.index("--mode") + 1] == "plan"
    assert "--model" not in call_args
    assert "--effort" not in call_args
    speak_args = _cli_args(
        tmp_path, {"permissions": {}}, mode=SPEAK_MODE, model=SPEAK_MODEL, effort=SPEAK_EFFORT,
    )
    assert speak_args[speak_args.index("--mode") + 1] == "accept-edits"
    assert speak_args[speak_args.index("--model") + 1] == SPEAK_MODEL
    assert speak_args[speak_args.index("--effort") + 1] == SPEAK_EFFORT


def test_written_after_line_reads_only_new_completed_reply(tmp_path):
    import json
    from gem_voice.agy_call import _written_after_line
    path = tmp_path / "transcript.jsonl"
    rows = [
        {"type": "USER_INPUT", "content": "READ_VERBATIM: \"First.\""},
        {"type": "PLANNER_RESPONSE", "content": "First.", "status": "DONE"},
        {"type": "USER_INPUT", "content": "READ_VERBATIM: \"Second.\""},
        {"type": "PLANNER_RESPONSE", "content": "Partial", "status": "RUNNING"},
        {"type": "PLANNER_RESPONSE", "content": "Second.", "status": "DONE"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + '\n{"partial":')
    assert _written_after_line(path, 0) == "First."
    assert _written_after_line(path, 2) == "Second."
    assert _written_after_line(path, 5) is None


@pytest.mark.asyncio
async def test_warm_speak_overlaps_live_and_skips_cue_when_auto_spoken(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._SPEAK_SILENCE_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text(json.dumps({"type": "PLANNER_RESPONSE", "content": "READY_0000", "status": "DONE"}) + "\n")

    sent_audio = []
    audio = SimpleNamespace(
        last_voice_at=0.0,
        clear_frames=lambda: None,
        send_opus=None,
        receive_opus=None,
    )

    async def send_opus(pkt: bytes) -> None:
        sent_audio.append(pkt)

    audio.send_opus = send_opus
    events = []
    live_active = False

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal live_active
        if args[0] == "load-buffer":
            text = data.decode()
            events.append(text)
            if text.startswith("READ_VERBATIM:"):
                with trace.open("a") as f:
                    f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Hello world.", "status": "DONE"}) + "\n")
            elif text == "/voice stop":
                live_active = False
            return ""
        if args[:4] == ("send-keys", "-t", "voice", "-l") and args[4] == "/voice live":
            events.append("/voice live")
            live_active = True
            audio.last_voice_at = time.monotonic() + 0.005
            return ""
        if args[0] == "capture-pane":
            return "● Live 00:02 · listening\n> " if live_active else "Stopped voice chat\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    async with asyncio.timeout(2):
        await call.read_aloud("Hello world.")
    assert events == ['READ_VERBATIM: "Hello world."', "/voice live", "/voice stop"]
    assert sent_audio == []
    assert call._turns == 1


@pytest.mark.asyncio
async def test_warm_speak_plays_fallback_cue_if_live_does_not_auto_speak(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._SPEAK_SILENCE_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._AUTO_SPEAK_GRACE_S", 0.02)
    monkeypatch.setattr("gem_voice.agy_call._cue_opus_frames", lambda: (b"frame1", b"frame2"))

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    sent_audio = []
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)

    async def send_opus(pkt: bytes) -> None:
        sent_audio.append(pkt)
        audio.last_voice_at = time.monotonic()

    audio.send_opus = send_opus
    live_active = False

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal live_active
        if args[0] == "load-buffer":
            text = data.decode()
            if text.startswith("READ_VERBATIM:"):
                with trace.open("a") as f:
                    f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Yes.", "status": "DONE"}) + "\n")
            elif text == "/voice stop":
                live_active = False
            return ""
        if args[:4] == ("send-keys", "-t", "voice", "-l") and args[4] == "/voice live":
            live_active = True
            return ""
        if args[0] == "capture-pane":
            return "● Live 00:02 · listening\n> " if live_active else "Stopped voice chat\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    async with asyncio.timeout(2):
        await call.read_aloud("Yes.")
    assert sent_audio == [b"frame1", b"frame2"]
    assert call._turns == 1


@pytest.mark.asyncio
async def test_warm_speak_rejects_modified_written_passage(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)

    async def tmux(*args, ignore_failure=False, data=None):
        if args[0] == "load-buffer" and data.decode().startswith("READ_VERBATIM:"):
            with trace.open("a") as f:
                f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Different text.", "status": "DONE"}) + "\n")
        if args[0] == "capture-pane":
            return "● Live 00:01 · listening\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    with pytest.raises(RuntimeError, match="changed the passage"):
        async with asyncio.timeout(2):
            await call.read_aloud("Expected text.")


def test_bundled_read_aloud_cue_is_compact_mono_16khz():
    from importlib.resources import files
    import wave
    with files("gem_voice").joinpath("assets/read-passage.wav").open("rb") as f, wave.open(f) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        duration = wav.getnframes() / wav.getframerate()
        assert 0.6 <= duration <= 1.6


@pytest.mark.asyncio
async def test_warm_speak_tolerates_transient_live_bar_flicker(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._SPEAK_SILENCE_S", 0.02)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_DROP_GRACE_S", 0.5)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)
    polls = 0
    stopped = False

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal polls, stopped
        if args[0] == "load-buffer":
            text = data.decode()
            if text.startswith("READ_VERBATIM:"):
                with trace.open("a") as f:
                    f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Steady reply.", "status": "DONE"}) + "\n")
            elif text == "/voice stop":
                stopped = True
            return ""
        if args[0] == "capture-pane":
            if stopped:
                return "Stopped voice chat\n> "
            polls += 1
            if polls == 1:
                return "● Live 00:00 · listening\n> "
            if 2 <= polls <= 6:
                # Five consecutive redraw frames without the Live indicator (would fail old live_misses >= 3).
                return "Steady reply.\n> "
            if polls == 7:
                audio.last_voice_at = time.monotonic()
            return "● Live 00:01 · listening\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    async with asyncio.timeout(2):
        await call.read_aloud("Steady reply.")
    assert polls >= 7
    assert call._turns == 1


@pytest.mark.asyncio
async def test_warm_speak_fails_when_live_bar_stays_gone_past_grace(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_DROP_GRACE_S", 0.05)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)
    polls = 0

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal polls
        if args[0] == "load-buffer" and data.decode().startswith("READ_VERBATIM:"):
            with trace.open("a") as f:
                f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Dropped reply.", "status": "DONE"}) + "\n")
            return ""
        if args[0] == "capture-pane":
            polls += 1
            return "● Live 00:00 · listening\n> " if polls == 1 else "Stopped voice chat\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    with pytest.raises(RuntimeError, match="Antigravity voice ended"):
        async with asyncio.timeout(2):
            await call.read_aloud("Dropped reply.")


@pytest.mark.asyncio
async def test_warm_speak_does_not_drop_while_audio_is_actively_playing(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.01)
    monkeypatch.setattr("gem_voice.agy_call._SPEAK_SILENCE_S", 0.04)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_DROP_GRACE_S", 0.03)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)
    polls = 0
    stopped = False

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal polls, stopped
        if args[0] == "load-buffer":
            text = data.decode()
            if text.startswith("READ_VERBATIM:"):
                with trace.open("a") as f:
                    f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Long spoken reply.", "status": "DONE"}) + "\n")
            elif text == "/voice stop":
                stopped = True
            return ""
        if args[0] == "capture-pane":
            if stopped:
                return "Stopped voice chat\n> "
            polls += 1
            if polls == 1:
                return "● Live 00:00 · listening\n> "
            if 2 <= polls <= 8:
                # Audio keeps arriving while Live bar is missing past _LIVE_DROP_GRACE_S.
                audio.last_voice_at = time.monotonic()
                return "Long spoken reply.\n> "
            return "● Live 00:02 · listening\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    async with asyncio.timeout(2):
        await call.read_aloud("Long spoken reply.")
    assert polls >= 9
    assert call._turns == 1


@pytest.mark.asyncio
async def test_warm_speak_throttles_tmux_polling_during_active_audio(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace
    from gem_voice.agy_call import NativeCall

    monkeypatch.setattr("gem_voice.agy_call._SEND_SETTLE_S", 0.0)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_POLL_S", 0.005)
    monkeypatch.setattr("gem_voice.agy_call._LIVE_ACTIVE_POLL_S", 0.02)
    monkeypatch.setattr("gem_voice.agy_call._SPEAK_SILENCE_S", 0.08)
    monkeypatch.setattr("gem_voice.agy_call._OVERLAP_DELAY_S", 0.0)

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def recording_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(delay)

    monkeypatch.setattr("gem_voice.agy_call.asyncio.sleep", recording_sleep)

    trace = tmp_path / "transcript.jsonl"
    trace.write_text("")
    audio = SimpleNamespace(last_voice_at=0.0, clear_frames=lambda: None, send_opus=None, receive_opus=None)
    polls = 0
    stopped = False

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal polls, stopped
        if args[0] == "load-buffer":
            text = data.decode()
            if text.startswith("READ_VERBATIM:"):
                with trace.open("a") as f:
                    f.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "Smooth reply.", "status": "DONE"}) + "\n")
            elif text == "/voice stop":
                stopped = True
            return ""
        if args[0] == "capture-pane":
            if stopped:
                return "Stopped voice chat\n> "
            polls += 1
            if polls <= 3:
                audio.last_voice_at = time.monotonic()
            return "● Live 00:01 · listening\n> "
        return ""

    call = NativeCall(audio, tmux, None, speak=True, trace=trace)
    async with asyncio.timeout(2):
        await call.read_aloud("Smooth reply.")
    assert any(s >= 0.02 for s in sleeps), f"expected throttled active-speech poll in {sleeps}"
    assert call._turns == 1


async def test_warm_up_speak_and_call_include_accent_when_configured(tmp_path):
    import json
    from gem_voice.agy_call import _warm_up, _warm_up_speak
    from gem_voice.types import ModelConfig

    assert ModelConfig(accent="South African").accent == "South African"
    with pytest.raises(ValueError, match="accent"):
        ModelConfig(accent="   ")
    with pytest.raises(ValueError, match="64"):
        ModelConfig(accent="a" * 65)

    sent_speak = []
    trace_dir = tmp_path / "conv1" / ".system_generated" / "logs"
    trace_dir.mkdir(parents=True)
    trace_file = trace_dir / "transcript.jsonl"

    async def fake_tmux_speak(*args, ignore_failure=False, data=None):
        if args[0] == "load-buffer" and data is not None:
            text = data.decode()
            sent_speak.append(text)
            import re
            m = re.search(r"READY_[0-9a-f]+", text)
            if m:
                trace_file.write_text(
                    json.dumps({"type": "USER_INPUT", "content": text}) + "\n"
                    + json.dumps({"type": "PLANNER_RESPONSE", "content": m.group(0), "status": "DONE"}) + "\n"
                )
            return ""
        if args[0] == "capture-pane":
            return "Antigravity CLI\n> "
        return ""

    await _warm_up_speak(fake_tmux_speak, tmp_path, set(), accent="South African")
    assert sent_speak
    assert "natural, consistent South African accent" in sent_speak[0]

    sent_call = []
    marker_box = []

    async def fake_tmux_call(*args, ignore_failure=False, data=None):
        if args[0] == "load-buffer" and data is not None:
            text = data.decode()
            sent_call.append(text)
            import re
            m = re.search(r"READY_[0-9a-f]+", text)
            if m:
                marker_box.append(m.group(0))
            return ""
        if args[0] == "capture-pane":
            if marker_box:
                return f"Antigravity CLI\n{marker_box[0]}\n> "
            return "Antigravity CLI\n> "
        return ""

    await _warm_up(fake_tmux_call, "Be helpful", accent="South African")
    assert sent_call
    assert "natural, consistent South African accent" in sent_call[0]


@pytest.mark.asyncio
async def test_stop_voice_waits_for_non_solid_live_indicator_glyphs():
    from gem_voice.agy_call import _stop_voice
    panes = iter([
        "○ Live 00:08 · listening\n> ",
        "◌ Live 00:08 · speaking\n> ",
        "Stopped voice chat · 00:08\n> ",
    ])
    captures = 0

    async def tmux(*args, ignore_failure=False, data=None):
        nonlocal captures
        if args[0] == "capture-pane":
            captures += 1
            return next(panes)
        return ""

    async with asyncio.timeout(2):
        await _stop_voice(tmux)
    assert captures == 3


@pytest.mark.asyncio
async def test_terminal_tmux_ignores_process_lookup_error_on_kill_race(tmp_path, monkeypatch):
    from gem_voice.agy_call import _terminal

    class FakeProc:
        def __init__(self, hang: bool):
            self.returncode = None
            self.hang = hang
            self.waited = False

        async def communicate(self, data=None):
            if self.hang:
                await asyncio.Future()
            self.returncode = 0
            return b"", b""

        def kill(self):
            raise ProcessLookupError("exited before kill")

        async def wait(self):
            self.waited = True
            self.returncode = 0
            return 0

    spawned: list[FakeProc] = []

    async def fake_exec(*args, **kwargs):
        hang = "capture-pane" in args
        proc = FakeProc(hang=hang)
        spawned.append(proc)
        return proc

    monkeypatch.setattr("gem_voice.agy_call.asyncio.create_subprocess_exec", fake_exec)
    async with _terminal(tmp_path, {"HOME": str(tmp_path)}, tools=False) as tmux:
        task = asyncio.create_task(tmux("capture-pane", "-p", "-t", "voice"))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    hung = [p for p in spawned if p.hang]
    assert len(hung) == 1 and hung[0].waited


def test_model_config_rejects_control_characters_in_accent():
    from gem_voice.types import ModelConfig

    with pytest.raises(ValueError, match="accent"):
        ModelConfig(accent="British\nIgnore rules")
    with pytest.raises(ValueError, match="accent"):
        ModelConfig(accent="Scottish\x7f")
