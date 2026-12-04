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
    from gem_voice.agy_call import SPEAK_EFFORT, SPEAK_MODEL, _cli_args
    call_args = _cli_args(tmp_path, {"permissions": {}}, model=None, effort=None)
    assert "--model" not in call_args
    assert "--effort" not in call_args
    speak_args = _cli_args(tmp_path, {"permissions": {}}, model=SPEAK_MODEL, effort=SPEAK_EFFORT)
    assert speak_args[speak_args.index("--model") + 1] == SPEAK_MODEL
    assert speak_args[speak_args.index("--effort") + 1] == SPEAK_EFFORT


def test_bundled_read_aloud_cue_is_compact_mono_16khz():
    from importlib.resources import files
    import wave
    with files("gem_voice").joinpath("assets/read-passage.wav").open("rb") as f, wave.open(f) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        duration = wav.getnframes() / wav.getframerate()
        assert 0.6 <= duration <= 1.6
