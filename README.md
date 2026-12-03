# gem-voice

gem-voice connects a Discord bot's Opus streams to the voice mode of a
signed-in Antigravity CLI on Linux. The parent bot owns Discord access checks,
the voice connection and tool authorization. The daemon owns a private terminal,
microphone and speaker for each conversation.

## Calls and read-aloud

On a call, the daemon completes a text turn with the supplied persona, starts
`/voice live`, and connects the caller's Opus packets to the virtual microphone.
Speech on the virtual speaker returns to the bot as 20 ms Opus packets.
The bot can expose a set of tools for the caller through a temporary
authenticated MCP endpoint. Calls, results and audio are scoped to their
originating session.

In read-aloud mode, the daemon supplies the finished reply as quoted text and
plays a fixed local cue asking Antigravity to read the passage. Antigravity
produces the speech. The read-aloud conversation has no Discord tools.
The parent can cancel a pending or playing reply, or leave to end the session.

## Install

Use Python 3.12+, a signed-in Antigravity CLI with access to voice mode,
`tmux`, PulseAudio (`pulseaudio`, `pactl`, `pacat`, `parec`), and libopus.
Install the Python package in a virtual environment:

```sh
python3 -m venv venv
venv/bin/pip install -e '.[dev]'
```

Configure a dedicated private `AGY_VOICE_HOME`. Sign in to `agy` using that
home, complete its onboarding, and trust an empty `AGY_VOICE_WORKSPACE`
directory inside it. The daemon uses the profile's native OAuth session.
It manages the MCP and tool-permission hook files in that profile. The
workspace and profile must be inaccessible to other users.

`.env.example` lists settings for local runs. The example systemd user unit
reads its overrides from `~/.config/gem-voice/service.env`. Run the daemon with
`venv/bin/python -m gem_voice`. The default Unix socket is
`$XDG_RUNTIME_DIR/gem-voice-agy.sock`.

## Parent protocol

Use newline-delimited JSON on the private Unix socket. One parent connection
owns the active session. Requests carry an `id`; responses echo it with `ok`.
A `join` supplies the `mode` (`call` or `speak`), `owner_user_id`,
`persona` and `model_config` (optional native `voice` and `interrupt`).
Call-mode joins can include tool declarations. Send `audio_in` with a
base64-encoded Opus packet, or `say` with a completed read-aloud reply.
The daemon emits `audio_out`, `audio_flush`, `tool_call` and `session_ended`.
Return tool results through `tool_response` with the original session and
call identifiers. The parent can request `status`, `cancel_say` or `leave`.
Disconnecting releases the audio devices and CLI.

## Verification

Run `venv/bin/pytest -q` for local tests. To check the signed-in transport,
prepare a short synthetic spoken question as 48 kHz mono signed 16-bit
little-endian PCM and run:

```sh
venv/bin/python scripts/probe_agy_voice.py \
  --workspace "$AGY_VOICE_WORKSPACE" --speech question.s16le --reply response.wav
```

Listen to the WAV or transcribe it to verify the answer. A successful CLI login
or text turn alone does not verify live audio.

## License

MIT. See [LICENSE](LICENSE).
