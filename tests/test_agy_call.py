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
        {"type": "PLANNER_RESPONSE", "content": "Silver otters swim before sunrise."},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + '\n{"partial":')
    assert _written_passage(path, "unique-token") == rows[-1]["content"]
    assert _written_passage(path, "different-token") is None
