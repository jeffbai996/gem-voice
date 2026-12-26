"""Native voice session tests with controllable transport contexts."""
import asyncio
import base64
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from gem_voice.session import Session, SessionAlreadyActiveError
from gem_voice.types import Config, ModelConfig, Persona, SessionEventType


PERSONA = Persona("P", "Be P.")
TOOLS = [{"name": "lookup", "description": "Find information"}]


@pytest.fixture
def config(tmp_path):
    return Config(tmp_path)


async def test_call_routes_opus_and_binds_owner(config, native_transport):
    session = Session(config)
    session_id = await session.start(PERSONA, ModelConfig(voice="Cleo", interrupt=False), "alice", mode="call")
    try:
        call = native_transport.calls[0]
        assert call.options["duplex"] is False
        assert call.options["workspace"] == config.agy_voice_workspace
        assert call.options["voice"] == "Cleo"
        assert "LIVE VOICE CALL" in call.options["persona"]
        assert session.status().active_session == session_id
        assert session.status().native_connected
        assert session.owner_user_id == "alice"

        with pytest.raises(SessionAlreadyActiveError):
            await session.start(PERSONA, ModelConfig(), "bob", mode="speak")
        assert session.owner_user_id == "alice"

        session.push_opus(b"in")
        assert await asyncio.wait_for(call.inbound.get(), 1) == b"in"
        call.outbound.put_nowait(b"")
        call.outbound.put_nowait(b"out")
        event = await asyncio.wait_for(session.events.get(), 1)
        assert event.to_dict() == {"event": "audio_out", "session_id": session_id, "b64": base64.b64encode(b"out").decode()}
        with pytest.raises(RuntimeError, match="speak"):
            await session.say("hi")
    finally:
        assert await session.stop()
    assert call.read_cancelled and call.closed.is_set()
    assert session.owner_user_id is None
    assert not await session.stop()


async def test_join_failure_rolls_back_both_contexts(config, native_transport):
    session = Session(config)
    native_transport.open_error = RuntimeError("workspace trust required")
    with pytest.raises(RuntimeError, match="workspace trust"):
        await session.start(PERSONA, ModelConfig(), "alice", TOOLS, mode="call")
    assert native_transport.calls[0].closed.is_set()
    assert native_transport.tool_servers[0].closed.is_set()
    assert session.status().active_session is None
    assert session.owner_user_id is None
    assert session.events.empty()

    native_transport.open_error = None
    await session.start(PERSONA, ModelConfig(), "bob", mode="call")
    assert session.owner_user_id == "bob"
    await session.stop()


async def test_speak_cancels_generation_and_coalesces_replacements(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(voice="Arlo", interrupt=False), "alice", mode="speak")
    first = await asyncio.wait_for(native_transport.entering.get(), 1)
    assert first.options["speak"] is True
    assert first.options["duplex"] is False
    assert first.options["mcp_config"] is None
    assert first.options["voice"] == "Arlo"
    assert "LIVE VOICE CALL" not in first.options["persona"]
    try:
        await session.say(" first reply ")
        assert await asyncio.wait_for(first.spoken.get(), 1) == " first reply "
        session.push_opus(b"not for speak")
        assert first.inbound.empty()

        first.outbound.put_nowait(b"discard")
        await asyncio.sleep(0)
        assert session.events.qsize() == 1
        first.hold_close = asyncio.Event()
        assert await session.cancel_say()
        assert not await session.cancel_say()
        flush = await asyncio.wait_for(session.events.get(), 1)
        assert flush.type == SessionEventType.AUDIO_FLUSH
        await asyncio.wait_for(first.closing.wait(), 1)

        await session.say("superseded")
        await session.say("latest")
        assert len(native_transport.calls) == 1
        first.hold_close.set()
        second = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert first.closed.is_set() and first.read_cancelled
        assert await asyncio.wait_for(second.spoken.get(), 1) == "latest"
        assert len(native_transport.calls) == 2
        assert (await session.events.get()).type == SessionEventType.AUDIO_FLUSH
        second.outbound.put_nowait(b"fresh")
        event = await asyncio.wait_for(session.events.get(), 1)
        assert base64.b64decode(event.data["b64"]) == b"fresh"
    finally:
        for call in native_transport.calls:
            if call.hold_close:
                call.hold_close.set()
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_overlapping_stop_waits_for_the_same_speak_cleanup(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "alice", mode="speak")
    call = await asyncio.wait_for(native_transport.entering.get(), 1)
    await session.say("hello")
    await asyncio.wait_for(call.spoken.get(), 1)
    call.hold_close = asyncio.Event()
    assert await session.cancel_say()
    await asyncio.wait_for(call.closing.wait(), 1)
    await session.say("pending")

    stop1 = asyncio.create_task(session.stop())
    stop2 = asyncio.create_task(session.stop())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="active speak"):
        await session.say("late")
    with pytest.raises(SessionAlreadyActiveError):
        await session.start(PERSONA, ModelConfig(), "bob", mode="speak")
    call.hold_close.set()
    assert await asyncio.wait_for(asyncio.gather(stop1, stop2), 1) == [True, False]
    assert call.closed.is_set()
    assert len(native_transport.calls) == 1
    assert session.events.empty()


@pytest.mark.parametrize(
    "limits,reason",
    [({"idle_timeout_s": 0.03}, "idle_timeout"), ({"hard_max_s": 0.03}, "hard_max_duration")],
)
async def test_watchdog_unblocks_native_read_and_notifies_parent(config, native_transport, limits, reason):
    session = Session(replace(config, **limits))
    session_id = await session.start(PERSONA, ModelConfig(), "alice", mode="call")
    event = await asyncio.wait_for(session.events.get(), 1)
    assert event.type == SessionEventType.SESSION_ENDED
    assert event.data["reason"] == reason
    assert event.data["session_id"] == session_id
    assert native_transport.calls[0].closed.is_set()
    assert native_transport.calls[0].read_cancelled
    assert session.status().active_session is None


async def test_stop_does_not_interrupt_native_exit_after_audio_failure(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "alice", mode="call")
    call = native_transport.calls[0]
    call.hold_close = asyncio.Event()
    call.outbound.put_nowait(EOFError("transport closed"))
    await asyncio.wait_for(call.closing.wait(), 1)
    stop = asyncio.create_task(session.stop())
    await asyncio.sleep(0)
    assert not stop.done()
    call.hold_close.set()
    await asyncio.wait_for(stop, 1)
    assert call.closed.is_set()


async def test_tool_deadline_cancellation_and_generation_fence(config, native_transport, monkeypatch):
    monkeypatch.setattr("gem_voice.session._TOOL_RESPONSE_TIMEOUT_S", 0.05)
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "alice", TOOLS, mode="call")
    call = native_transport.calls[0]
    tool_server = native_transport.tool_servers[0]
    assert call.options["mcp_config"] == native_transport.mcp_config
    assert tool_server.tools == TOOLS
    assert "error" in await tool_server.dispatch("unknown", {})

    request = asyncio.create_task(tool_server.dispatch("lookup", {"query": "test"}))
    event = await asyncio.wait_for(session.events.get(), 1)
    assert event.type == SessionEventType.TOOL_CALL
    assert session.event_is_current(event)
    assert event.data["args"] == {"query": "test"}
    assert event.data["session_id"] == session.status().active_session
    call_id = event.data["call_id"]
    assert not await session.push_tool_response(call_id, "wrong", {})
    assert not await session.push_tool_response(call_id, "lookup", {}, session_id="old-session")
    assert await session.push_tool_response(call_id, "lookup", {"value": 42})
    assert await request == {"value": 42}

    expired = await tool_server.dispatch("lookup", {})
    assert "timed out" in expired["error"]
    expired_event = session.events.get_nowait()
    assert not session.event_is_current(expired_event)

    request = asyncio.create_task(tool_server.dispatch("lookup", {}))
    pending_event = await asyncio.wait_for(session.events.get(), 1)
    await session.stop()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert tool_server.closed.is_set()
    await session.start(PERSONA, ModelConfig(), "alice", TOOLS, mode="call")
    try:
        assert not session.event_is_current(pending_event)
        assert not await session.push_tool_response(pending_event.data["call_id"], "lookup", {})
        assert "error" in await tool_server.dispatch("lookup", {})
    finally:
        await session.stop()


async def test_persona_includes_optional_memory(config, native_transport, monkeypatch):
    fetch = AsyncMock(return_value=["recent context"])
    monkeypatch.setattr("gem_voice.session.fetch_context", fetch)
    session = Session(replace(config, memory_store_url="http://memory"))
    await session.start(Persona("P", "Be P", "query"), ModelConfig(), "alice", mode="call")
    try:
        prompt = native_transport.calls[0].options["persona"]
        assert "The current date and time" in prompt
        assert "Relevant context:\n- recent context" in prompt
        assert prompt.endswith("No markdown, lists, or emoji.")
        fetch.assert_awaited_once_with(query="query", base_url="http://memory", timeout_s=2.0)
    finally:
        await session.stop()


async def test_opus_backpressure_and_drain(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "alice", TOOLS, mode="call")
    try:
        call = native_transport.calls[0]
        for number in range(201):
            session.push_opus(number.to_bytes(2))
        assert await asyncio.wait_for(call.inbound.get(), 1) == b"\x00\x01"

        for _ in range(220):
            call.outbound.put_nowait(b"packet")
        await asyncio.sleep(0)
        assert session.events.full()
        tools = native_transport.tool_servers[0]
        assert await tools.dispatch("lookup", {}) == {"error": "voice IPC output is busy"}
        # The receive pump holds at most one additional packet while waiting for IPC.
        assert call.outbound.qsize() == 19
        session.events.get_nowait()
        await asyncio.sleep(0)
        assert session.events.full()
        assert call.outbound.qsize() == 18
    finally:
        await session.stop()
    assert session.events.empty()
    assert call.closed.is_set()


async def test_finished_read_aloud_reuses_warm_cli_and_recycles_at_limit(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        warm = await asyncio.wait_for(native_transport.entering.get(), 1)
        warm.speech_done.set()
        await session.say("first")
        assert await asyncio.wait_for(warm.spoken.get(), 1) == "first"
        await asyncio.sleep(0)
        assert not warm.closed.is_set()

        # Mark the turn limit reached during the second utterance so it recycles after finishing.
        warm.speech_done.clear()
        await session.say("second")
        assert await asyncio.wait_for(warm.spoken.get(), 1) == "second"
        assert len(native_transport.calls) == 1
        warm.needs_recycle = True
        warm.speech_done.set()

        await asyncio.wait_for(warm.closed.wait(), 1)
        fresh = await asyncio.wait_for(native_transport.entering.get(), 1)
        fresh.speech_done.set()
        await session.say("third")
        assert await asyncio.wait_for(fresh.spoken.get(), 1) == "third"
        assert len(native_transport.calls) == 2
    finally:
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_speak_recovers_when_background_prewarm_fails(config, native_transport):
    native_transport.open_errors = [RuntimeError("transient warm failure"), None]
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        failed = await asyncio.wait_for(native_transport.entering.get(), 1)
        await asyncio.wait_for(failed.closed.wait(), 1)
        assert session.status().active_session is not None
        await session.say("hello after retry")
        fresh = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert await asyncio.wait_for(fresh.spoken.get(), 1) == "hello after retry"
    finally:
        await session.stop()
    assert fresh.closed.is_set()


async def test_call_logs_unwrapped_sub_exception_from_taskgroup(config, native_transport, caplog):
    import logging
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "alice", mode="call")
    call = native_transport.calls[0]
    with caplog.at_level(logging.WARNING, logger="gem_voice.session"):
        call.outbound.put_nowait(RuntimeError("Antigravity voice ended."))
        event = await asyncio.wait_for(session.events.get(), 1)
    assert event.type == SessionEventType.SESSION_ENDED
    assert event.data["reason"] == "transport_error"
    warnings = [r for r in caplog.records if r.getMessage() == "voice_transport_failed"]
    assert len(warnings) == 1
    assert "Antigravity voice ended." in warnings[0].error
    assert "TaskGroup" not in warnings[0].error


async def test_speak_retries_once_on_transient_turn_failure_and_stays_in_vc(config, native_transport, caplog):
    import logging
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        first.read_error = RuntimeError("Antigravity voice ended.")
        first.speech_done.set()

        with caplog.at_level(logging.WARNING, logger="gem_voice.session"):
            await session.say("retry me cleanly")
            assert await asyncio.wait_for(first.spoken.get(), 1) == "retry me cleanly"
            await asyncio.wait_for(first.closed.wait(), 1)

            second = await asyncio.wait_for(native_transport.entering.get(), 1)
            assert await asyncio.wait_for(second.spoken.get(), 1) == "retry me cleanly"
            second.outbound.put_nowait(b"recovered audio")
            event = await asyncio.wait_for(session.events.get(), 1)
            assert event.type == SessionEventType.AUDIO_OUT
            assert base64.b64decode(event.data["b64"]) == b"recovered audio"
            second.speech_done.set()
            await asyncio.sleep(0)

        assert session.status().active_session is not None
        assert session.events.empty()
        warnings = [r for r in caplog.records if r.getMessage() == "voice_speak_turn_failed"]
        assert len(warnings) == 1
        assert warnings[0].error == "Antigravity voice ended."
        assert warnings[0].will_retry is True
        assert "TaskGroup" not in warnings[0].error
    finally:
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_speak_stays_in_vc_and_flushes_when_failure_happens_after_audio_started(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        await session.say("half spoken")
        assert await asyncio.wait_for(first.spoken.get(), 1) == "half spoken"
        first.outbound.put_nowait(b"partial audio")
        audio_ev = await asyncio.wait_for(session.events.get(), 1)
        assert audio_ev.type == SessionEventType.AUDIO_OUT

        first.read_error = RuntimeError("Antigravity voice ended.")
        first.speech_done.set()
        await asyncio.wait_for(first.closed.wait(), 1)

        flush_ev = await asyncio.wait_for(session.events.get(), 1)
        assert flush_ev.type == SessionEventType.AUDIO_FLUSH
        assert session.status().active_session is not None
        # Did not replay the half-spoken utterance or prewarm in a loop.
        assert len(native_transport.calls) == 1

        # Next utterance opens a fresh session and succeeds.
        await session.say("next message")
        second = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert await asyncio.wait_for(second.spoken.get(), 1) == "next message"
        second.speech_done.set()
    finally:
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_speak_stays_in_vc_when_retry_also_fails(config, native_transport, caplog):
    import logging
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        first.read_error = RuntimeError("first glitch")
        first.speech_done.set()

        with caplog.at_level(logging.WARNING, logger="gem_voice.session"):
            await session.say("cursed utterance")
            assert await asyncio.wait_for(first.spoken.get(), 1) == "cursed utterance"
            await asyncio.wait_for(first.closed.wait(), 1)

            second = await asyncio.wait_for(native_transport.entering.get(), 1)
            second.read_error = RuntimeError("second glitch")
            second.speech_done.set()
            assert await asyncio.wait_for(second.spoken.get(), 1) == "cursed utterance"
            await asyncio.wait_for(second.closed.wait(), 1)

        assert session.status().active_session is not None
        assert session.events.empty()
        warnings = [r for r in caplog.records if r.getMessage() == "voice_speak_turn_failed"]
        assert [(w.error, w.attempt, w.will_retry) for w in warnings] == [
            ("first glitch", 1, True),
            ("second glitch", 2, False),
        ]

        # Session stays alive and handles the next utterance cleanly.
        await session.say("fresh utterance")
        third = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert await asyncio.wait_for(third.spoken.get(), 1) == "fresh utterance"
        third.speech_done.set()
    finally:
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_speak_cancel_during_failure_cleanup_aborts_retry(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        first.hold_close = asyncio.Event()
        first.read_error = RuntimeError("transient glitch")

        await session.say("will be cancelled")
        assert await asyncio.wait_for(first.spoken.get(), 1) == "will be cancelled"
        first.speech_done.set()
        await asyncio.wait_for(first.closing.wait(), 1)

        assert await session.cancel_say()
        flush = await asyncio.wait_for(session.events.get(), 1)
        assert flush.type == SessionEventType.AUDIO_FLUSH
        first.hold_close.set()
        await asyncio.wait_for(first.closed.wait(), 1)

        # Next call opens for prewarm/next turn, NOT to replay the cancelled utterance.
        second = await asyncio.wait_for(native_transport.entering.get(), 1)
        await asyncio.sleep(0.02)
        assert second.spoken.empty()
        await session.say("replacement")
        assert await asyncio.wait_for(second.spoken.get(), 1) == "replacement"
        second.speech_done.set()
    finally:
        for call in native_transport.calls:
            if call.hold_close:
                call.hold_close.set()
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_speak_cancel_right_as_prewarm_completes_closes_opened_call(config, native_transport):
    native_transport.allow_open = asyncio.Event()
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        await session.say("first")
        # Let speak_once enter acquire_warm() and suspend awaiting warm_task.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        # Complete prewarm so warm_task resolves with (stack, first) and schedules
        # speak_once's wakeup, then cancel_say() before speak_once resumes.
        native_transport.allow_open.set()
        await asyncio.sleep(0)
        assert await session.cancel_say()

        # The already-opened warm call must be closed instead of leaked holding voice.lock.
        await asyncio.wait_for(first.closed.wait(), 1)
    finally:
        native_transport.allow_open.set()
        await session.stop()
    assert all(call.closed.is_set() for call in native_transport.calls)


async def test_warm_speak_reuse_clears_stale_frames_before_next_turn_receiver(config, native_transport):
    session = Session(config)
    await session.start(PERSONA, ModelConfig(), "caller", mode="speak")
    try:
        warm = await asyncio.wait_for(native_transport.entering.get(), 1)
        cleared = 0

        def clear_frames() -> None:
            nonlocal cleared
            cleared += 1
            while not warm.outbound.empty():
                warm.outbound.get_nowait()

        warm.clear_frames = clear_frames
        warm.speech_done.set()

        # Turn 1 completes cleanly.
        await session.say("turn one")
        assert await asyncio.wait_for(warm.spoken.get(), 1) == "turn one"
        while session._active is not None and session._active.say_task is not None:
            await asyncio.sleep(0)

        # Simulate stale Turn 1 audio sitting in the buffer before Turn 2 begins.
        warm.outbound.put_nowait(b"stale turn1 audio")
        warm.speech_done.clear()

        await session.say("turn two")
        assert await asyncio.wait_for(warm.spoken.get(), 1) == "turn two"
        assert len(native_transport.calls) == 1
        assert cleared == 2
        # Only Turn 2 audio should reach Discord events; stale Turn 1 audio was cleared.
        warm.outbound.put_nowait(b"fresh turn2 audio")
        ev = await asyncio.wait_for(session.events.get(), 1)
        assert ev.type == SessionEventType.AUDIO_OUT
        assert base64.b64decode(ev.data["b64"]) == b"fresh turn2 audio"
        warm.speech_done.set()
    finally:
        await session.stop()
    assert warm.closed.is_set()


async def test_start_awaits_teardown_when_stopping_flips_during_ready_wakeup(config, native_transport):
    native_transport.allow_open = asyncio.Event()
    session = Session(config)
    join_task = asyncio.create_task(session.start(PERSONA, ModelConfig(), "alice", TOOLS, mode="call"))
    call = await asyncio.wait_for(native_transport.entering.get(), 1)
    call.hold_close = asyncio.Event()

    # Flip state.stopping immediately when state.ready resolves (before start() resumes),
    # while transport teardown is still in flight holding the call/lock open.
    state = session._active
    assert state is not None
    state.ready.add_done_callback(lambda _: (setattr(state, "stopping", True), state.stop_requested.set()))
    native_transport.allow_open.set()

    await asyncio.wait_for(call.closing.wait(), 1)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    # start() must NOT return join failure before teardown completes.
    assert not join_task.done()

    call.hold_close.set()
    with pytest.raises(RuntimeError, match="voice session ended during join"):
        await asyncio.wait_for(join_task, 1)

    assert call.closed.is_set()
    assert native_transport.tool_servers[0].closed.is_set()
    assert session._active is None
    assert session.status().active_session is None
    assert session.events.empty()

    # A subsequent join must succeed immediately with clean state.
    await session.start(PERSONA, ModelConfig(), "bob", mode="call")
    assert session.owner_user_id == "bob"
    await session.stop()
