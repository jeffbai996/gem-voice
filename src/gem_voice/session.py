"""Lifecycle and audio routing for a single subscription voice session."""
from __future__ import annotations

import asyncio
import base64
import datetime
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Protocol

from gem_voice.agy_call import open_agy_call
from gem_voice.memory_client import fetch_context
from gem_voice.types import (
    Config, ModelConfig, Persona, SessionEvent, SessionEventType, SessionMode, SessionStatus,
)

log = logging.getLogger(__name__)

_AUDIO_QUEUE_SIZE = 200
_TOOL_RESPONSE_TIMEOUT_S = 30
_MAX_PENDING_TOOLS = 16

_VOICE_OVERRIDE = (
    "IMPORTANT — you are on a LIVE VOICE CALL right now. The rules above "
    "about staying silent, opting out of replies, or skipping "
    "acknowledgments apply ONLY to text channels and are suspended for "
    "this call. Always respond out loud to the speaker, including greetings, "
    "mic tests, and small talk. Keep replies short, natural, and conversational. "
    "No markdown, lists, or emoji."
)


class SessionAlreadyActiveError(RuntimeError):
    pass


def _flatten_exceptions(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_flatten_exceptions(sub))
        return leaves
    return [exc]


def _format_exception(exc: BaseException) -> str:
    parts = [str(leaf).strip() or type(leaf).__name__ for leaf in _flatten_exceptions(exc)]
    return "; ".join(parts)


class _NativeCall(Protocol):
    async def send_opus(self, packet: bytes) -> None: ...
    async def receive_opus(self) -> bytes: ...
    async def read_aloud(self, text: str) -> None: ...


@dataclass
class _ActiveSession:
    id: str
    owner_user_id: str
    mode: SessionMode
    started_at: float
    last_activity: float
    ready: asyncio.Future[RuntimeError | None]
    stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    stopping: bool = False
    connected: bool = False
    call_closing: bool = False
    opus_in: asyncio.Queue[bytes] = field(default_factory=lambda: asyncio.Queue(_AUDIO_QUEUE_SIZE))
    opus_dropped: int = 0
    tools: dict[str, tuple[str, asyncio.Future[dict]]] = field(default_factory=dict)
    generation: int = 0
    say_ready: asyncio.Event = field(default_factory=asyncio.Event)
    say_text: str | None = None
    say_task: asyncio.Task[None] | None = None
    say_generation: int = 0
    say_closing: bool = False


class Session:
    """Own the native contexts, pending IPC events and bound session owner."""

    def __init__(self, config: Config):
        self._config = config
        self._started_at = time.monotonic()
        self._active: _ActiveSession | None = None
        self._events: asyncio.Queue[SessionEvent] = asyncio.Queue(_AUDIO_QUEUE_SIZE)

    @property
    def events(self) -> asyncio.Queue[SessionEvent]:
        return self._events

    @property
    def owner_user_id(self) -> str | None:
        return self._active.owner_user_id if self._active else None

    def status(self) -> SessionStatus:
        state = self._active
        active = state is not None and not state.stopping and state.ready.done()
        return SessionStatus(
            active_session=state.id if active else None,
            uptime_s=int(time.monotonic() - self._started_at),
            native_connected=active and state.connected,
        )

    async def start(
        self,
        persona: Persona,
        model_config: ModelConfig,
        owner_user_id: str,
        tools: list[dict] | None = None,
        *,
        mode: SessionMode,
    ) -> str:
        if self._active is not None:
            raise SessionAlreadyActiveError("session already active")
        if mode not in ("call", "speak"):
            raise ValueError("mode must be call or speak")
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if mode == "speak" and tools:
            raise ValueError("tools require call mode")

        loop = asyncio.get_running_loop()
        now = time.monotonic()
        state = _ActiveSession(
            id=f"sess-{uuid.uuid4().hex}",
            owner_user_id=owner_user_id,
            mode=mode,
            started_at=now,
            last_activity=now,
            ready=loop.create_future(),
        )
        self._active = state
        state.task = asyncio.create_task(self._run(state, persona, model_config, tools))
        try:
            error = await asyncio.shield(state.ready)
        except asyncio.CancelledError:
            await self._stop(state)
            raise
        if error is not None:
            raise error
        if state.stopping:
            await self._stop(state)
            raise RuntimeError("voice session ended during join")
        return state.id

    async def stop(self) -> bool:
        state = self._active
        if state is None:
            return False
        return await self._stop(state)

    async def _stop(self, state: _ActiveSession) -> bool:
        was_active = not state.stopping
        state.stopping = True
        state.stop_requested.set()
        if state.task is not None:
            await asyncio.shield(state.task)
        return was_active

    def push_opus(self, frame: bytes) -> None:
        state = self._active
        if state is None or state.stopping or state.mode != "call" or not frame:
            return
        state.last_activity = time.monotonic()
        if state.opus_in.full():
            state.opus_in.get_nowait()
            state.opus_dropped += 1
            if state.opus_dropped == 1 or state.opus_dropped % 100 == 0:
                log.warning("opus_in_overflow_drop_oldest", extra={"dropped_total": state.opus_dropped})
        state.opus_in.put_nowait(frame)

    async def say(self, text: str) -> None:
        state = self._active
        if state is None or state.stopping or state.mode != "speak" or not state.ready.done():
            raise RuntimeError("say requires an active speak session")
        if not text.strip():
            raise ValueError("say requires non-empty text")
        self._interrupt_say(state)
        state.last_activity = time.monotonic()
        state.say_text = text
        state.say_ready.set()

    async def cancel_say(self) -> bool:
        state = self._active
        if state is None or state.stopping or state.mode != "speak":
            return False
        return self._interrupt_say(state)

    def _interrupt_say(self, state: _ActiveSession) -> bool:
        task = state.say_task
        playing = task is not None and not task.done() and state.say_generation == state.generation
        pending = state.say_text is not None
        state.say_text = None
        if not (playing or pending):
            return False
        state.generation += 1
        state.connected = False
        if playing and not state.say_closing and not task.cancelling():
            task.cancel()

        # Speak emits only audio and flushes. Collapse the backlog into a
        # single flush before any frames from the replacement generation.
        self._drain_events()
        self._events.put_nowait(SessionEvent(SessionEventType.AUDIO_FLUSH, session_id=state.id))
        return True

    async def push_tool_response(
        self, call_id: str, name: str, response: dict, *, session_id: str | None = None,
    ) -> bool:
        state = self._active
        if state is None or state.stopping or (session_id is not None and session_id != state.id):
            return False
        pending = state.tools.get(call_id)
        if pending is None or pending[0] != name or pending[1].done():
            return False
        pending[1].set_result(response)
        return True

    def event_is_current(self, event: SessionEvent) -> bool:
        if event.session_id is None:
            return True
        state = self._active
        if state is None or state.stopping or state.id != event.session_id:
            return False
        if event.type == SessionEventType.TOOL_CALL:
            pending = state.tools.get(event.data["call_id"])
            return pending is not None and not pending[1].done()
        return event.type != SessionEventType.AUDIO_OUT or event.generation == state.generation

    async def _run(
        self, state: _ActiveSession, persona: Persona, model: ModelConfig, tools: list[dict] | None,
    ) -> None:
        transport = asyncio.create_task(self._run_transport(state, persona, model, tools))
        watchdog = asyncio.create_task(self._watchdog(state))
        stop = asyncio.create_task(state.stop_requested.wait())
        ended = None
        error = RuntimeError("voice join cancelled")
        try:
            done, _ = await asyncio.wait((transport, watchdog, stop), return_when=asyncio.FIRST_COMPLETED)
            if not state.stop_requested.is_set():
                if watchdog in done:
                    ended = watchdog.result()
                    error = RuntimeError(f"voice join ended: {ended.data['reason']}")
                else:
                    transport.result()
                    raise RuntimeError("native voice transport closed")
        except Exception as exc:
            detail = _format_exception(exc)
            log.warning("voice_transport_failed", extra={"error": detail, "session_id": state.id})
            error = RuntimeError(detail or "native voice transport failed")
            ended = SessionEvent(SessionEventType.SESSION_ENDED, {
                "session_id": state.id, "reason": "transport_error",
            })
        finally:
            state.stopping = True
            state.connected = False
            for task in (watchdog, stop):
                if not task.done():
                    task.cancel()
            if not transport.done() and not state.call_closing:
                transport.cancel()
            await asyncio.gather(transport, watchdog, stop, return_exceptions=True)

            self._drain_events()
            self._active = None
            if not state.ready.done():
                state.ready.set_result(error)
            elif ended is not None and not state.stop_requested.is_set():
                self._events.put_nowait(ended)

    async def _run_transport(
        self, state: _ActiveSession, persona: Persona, model: ModelConfig, tools: list[dict] | None,
    ) -> None:
        if state.stopping:
            return
        prompt = await self._compose_persona(persona, state.mode)
        if state.stopping:
            return
        if state.mode == "speak":
            state.ready.set_result(None)
            await self._run_speak(state, prompt, model.voice, model.accent)
            return

        async with AsyncExitStack() as stack:
            try:
                mcp_config = None
                if tools:
                    from gem_voice.agy_tools import voice_tool_server

                    allowed_names = {tool["name"] for tool in tools}

                    async def dispatch(name: str, args: dict) -> dict:
                        if name not in allowed_names:
                            return {"error": "tool is not available in this voice session"}
                        return await self._dispatch_tool(state, name, args)

                    mcp_config = await stack.enter_async_context(voice_tool_server(tools, dispatch))

                call = await stack.enter_async_context(open_agy_call(
                    self._config.agy_voice_workspace, persona=prompt, voice=model.voice,
                    duplex=model.interrupt, mcp_config=mcp_config, accent=model.accent,
                ))
                if state.stopping:
                    return
                state.connected = True
                state.last_activity = time.monotonic()
                state.ready.set_result(None)
                async with asyncio.TaskGroup() as tasks:
                    tasks.create_task(self._send_opus(state, call))
                    tasks.create_task(self._receive_opus(state, call, state.generation))
            finally:
                # A concurrent stop must wait for an exit already in progress.
                state.call_closing = True
                state.connected = False
                for _, future in state.tools.values():
                    future.cancel()

    async def _run_speak(
        self, state: _ActiveSession, prompt: str, voice: str | None, accent: str | None = None,
    ) -> None:
        warm_stack: AsyncExitStack | None = None
        warm_call: _NativeCall | None = None
        warm_task: asyncio.Task[tuple[AsyncExitStack, _NativeCall] | None] | None = None

        async def open_warm(*, swallow_error: bool) -> tuple[AsyncExitStack, _NativeCall] | None:
            stack = AsyncExitStack()
            try:
                call = await stack.enter_async_context(open_agy_call(
                    self._config.agy_voice_workspace, persona=prompt, voice=voice,
                    duplex=False, mcp_config=None, speak=True, accent=accent,
                ))
                return stack, call
            except BaseException as exc:
                await stack.aclose()
                if isinstance(exc, Exception) and swallow_error:
                    log.warning(
                        "voice_speak_prewarm_failed",
                        extra={"error": _format_exception(exc), "session_id": state.id},
                    )
                    return None
                raise

        async def close_warm() -> None:
            nonlocal warm_stack, warm_call, warm_task
            task, warm_task = warm_task, None
            if task is not None:
                if not task.done():
                    task.cancel()
                try:
                    opened = await task
                except BaseException:
                    opened = None
                if opened is not None:
                    stack, _ = opened
                    await stack.aclose()
            stack, warm_stack, warm_call = warm_stack, None, None
            if stack is not None:
                await stack.aclose()

        def ensure_prewarm() -> None:
            nonlocal warm_task
            if warm_call is None and warm_task is None and not state.stopping:
                warm_task = asyncio.create_task(open_warm(swallow_error=True))

        async def acquire_warm() -> _NativeCall:
            nonlocal warm_stack, warm_call, warm_task
            if warm_call is not None:
                return warm_call
            if warm_task is not None:
                task = warm_task
                try:
                    await task
                finally:
                    if warm_task is task:
                        warm_task = None
                    if task.done() and not task.cancelled() and task.exception() is None:
                        result = task.result()
                        if result is not None and warm_stack is None:
                            warm_stack, warm_call = result
                if warm_call is not None:
                    return warm_call
            opened = await open_warm(swallow_error=False)
            assert opened is not None
            warm_stack, warm_call = opened
            return warm_call

        async def speak_once(text: str, generation: int) -> bool:
            for attempt in range(2):
                if attempt > 0:
                    if state.stopping or generation != state.generation:
                        return True
                    # Re-arm cancellation now that the failed warm session is closed.
                    state.say_closing = False

                dispose = False
                read_finished = False
                emitted_audio = False

                def mark_audio() -> None:
                    nonlocal emitted_audio
                    emitted_audio = True

                try:
                    call = await acquire_warm()
                    if state.stopping or generation != state.generation:
                        dispose = True
                        return True
                    state.connected = True
                    clear_frames = getattr(call, "clear_frames", None)
                    if callable(clear_frames):
                        clear_frames()
                    async with asyncio.TaskGroup() as tasks:
                        receiver = tasks.create_task(
                            self._receive_opus(state, call, generation, on_audio=mark_audio)
                        )
                        try:
                            await call.read_aloud(text)
                            read_finished = True
                            state.say_closing = True
                        finally:
                            receiver.cancel()
                    if getattr(call, "needs_recycle", False):
                        dispose = True
                    return True
                except asyncio.CancelledError:
                    if not read_finished:
                        dispose = True
                    raise
                except BaseException as exc:
                    if not read_finished:
                        dispose = True
                    if not isinstance(exc, Exception):
                        raise
                    detail = _format_exception(exc)
                    can_retry = (
                        attempt == 0
                        and not emitted_audio
                        and not state.stopping
                        and generation == state.generation
                    )
                    log.warning(
                        "voice_speak_turn_failed",
                        extra={
                            "error": detail,
                            "attempt": attempt + 1,
                            "will_retry": can_retry,
                            "session_id": state.id,
                        },
                    )
                    if not can_retry:
                        if emitted_audio and not state.stopping and generation == state.generation:
                            self._drain_events()
                            self._events.put_nowait(
                                SessionEvent(SessionEventType.AUDIO_FLUSH, session_id=state.id)
                            )
                        return False
                finally:
                    state.say_closing = True
                    state.connected = False
                    if dispose:
                        await close_warm()
            return False

        should_prewarm = True
        try:
            while True:
                if state.say_text is None:
                    if should_prewarm:
                        ensure_prewarm()
                    await state.say_ready.wait()
                state.say_ready.clear()
                text = state.say_text
                state.say_text = None
                if text is None:
                    continue

                state.say_generation = state.generation
                task = asyncio.create_task(speak_once(text, state.say_generation))
                state.say_task = task
                state.say_closing = False
                try:
                    should_prewarm = await asyncio.shield(task)
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        if not state.say_closing and not task.done() and not task.cancelling():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        raise
                    should_prewarm = True
                finally:
                    state.say_task = None
        finally:
            state.call_closing = True
            state.connected = False
            await close_warm()

    async def _dispatch_tool(self, state: _ActiveSession, name: str, args: dict) -> dict:
        if self._active is not state or state.stopping or not state.connected:
            return {"error": "voice session no longer active"}
        if len(state.tools) >= _MAX_PENDING_TOOLS:
            return {"error": "too many pending voice tools"}

        call_id = uuid.uuid4().hex
        response = asyncio.get_running_loop().create_future()
        state.tools[call_id] = (name, response)
        try:
            self._events.put_nowait(SessionEvent(SessionEventType.TOOL_CALL, {
                "call_id": call_id, "name": name, "args": args, "session_id": state.id,
            }, session_id=state.id))
            async with asyncio.timeout(_TOOL_RESPONSE_TIMEOUT_S):
                return await response
        except asyncio.QueueFull:
            return {"error": "voice IPC output is busy"}
        except TimeoutError:
            return {"error": "voice tool response timed out"}
        finally:
            response.cancel()
            state.tools.pop(call_id)

    async def _send_opus(self, state: _ActiveSession, call: _NativeCall) -> None:
        while True:
            await call.send_opus(await state.opus_in.get())

    async def _receive_opus(
        self, state: _ActiveSession, call: _NativeCall, generation: int,
        *, on_audio: Callable[[], None] | None = None,
    ) -> None:
        while not state.stopping and generation == state.generation:
            frame = await call.receive_opus()
            if not frame:
                continue
            if on_audio is not None:
                on_audio()
            if state.mode == "speak":
                state.last_activity = time.monotonic()
            await self._events.put(SessionEvent(SessionEventType.AUDIO_OUT, {
                "b64": base64.b64encode(frame).decode("ascii"),
            }, session_id=state.id, generation=generation))

    async def _watchdog(self, state: _ActiveSession) -> SessionEvent:
        while True:
            now = time.monotonic()
            duration = now - state.started_at
            idle = now - state.last_activity
            hard_left = self._config.hard_max_s - duration
            idle_left = self._config.idle_timeout_s - idle
            if hard_left <= 0:
                return SessionEvent(SessionEventType.SESSION_ENDED, {
                    "session_id": state.id, "reason": "hard_max_duration", "duration_s": int(duration),
                })
            if idle_left <= 0:
                return SessionEvent(SessionEventType.SESSION_ENDED, {
                    "session_id": state.id, "reason": "idle_timeout", "idle_s": int(idle),
                })
            await asyncio.sleep(min(hard_left, idle_left))

    def _drain_events(self) -> None:
        while not self._events.empty():
            self._events.get_nowait()

    async def _compose_persona(self, persona: Persona, mode: SessionMode) -> str:
        now = datetime.datetime.now().astimezone().strftime("%A, %B %d %Y, %-I:%M %p %Z")
        prompt = f'{persona.system_prompt}\n\nThe current date and time is {now}. Treat this as "now".'
        if persona.memory_query:
            snippets = await fetch_context(
                query=persona.memory_query,
                base_url=self._config.memory_store_url,
                timeout_s=self._config.memory_store_timeout_s,
            )
            if snippets:
                context = "\n".join(f"- {snippet}" for snippet in snippets)
                prompt = f"{prompt}\n\nRelevant context:\n{context}"
        if mode == "call":
            prompt = f"{prompt}\n\n{_VOICE_OVERRIDE}"
        return prompt
