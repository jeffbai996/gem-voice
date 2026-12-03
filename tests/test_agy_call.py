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
