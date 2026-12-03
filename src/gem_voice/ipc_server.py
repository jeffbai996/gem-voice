"""Unix NDJSON protocol for the parent bot's private voice connection."""
from __future__ import annotations

import asyncio
import base64
import errno
import json
import logging
import os
import socket
import stat
from pathlib import Path
from typing import Any

from gem_voice.session import Session
from gem_voice.types import ModelConfig, Persona, SessionMode

log = logging.getLogger(__name__)

_WRITE_TIMEOUT_S = 5


class _IpcProtocol(asyncio.StreamReaderProtocol):
    """Signal disconnect even while a command is opening the native CLI."""

    def __init__(self, handler):
        # Persona, channel history and tool schemas travel together on join.
        reader = asyncio.StreamReader(limit=4 * 1024 * 1024)
        self.disconnected = asyncio.Event()
        super().__init__(reader, self._connected)
        self._handler = handler
        # StreamReaderProtocol keeps only a weak reference before connection_made.
        self._reader = reader

    def _connected(self, reader, writer):
        return self._handler(reader, writer, self.disconnected)

    def eof_received(self):
        self.disconnected.set()
        return super().eof_received()

    def connection_lost(self, exc):
        self.disconnected.set()
        super().connection_lost(exc)


class IpcServer:
    def __init__(self, socket_path: str, session_manager: Session):
        self.socket_path = socket_path
        self.sm = session_manager
        self._server: asyncio.AbstractServer | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._active_writer: asyncio.StreamWriter | None = None
        self._clients: dict[asyncio.Task, asyncio.StreamWriter] = {}
        self._closing = False

    async def start(self) -> None:
        path = Path(self.socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            existing = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(existing.st_mode) or existing.st_uid != os.geteuid():
                raise RuntimeError(f"refusing to replace {path}")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.setblocking(False)
                if probe.connect_ex(self.socket_path) != errno.ECONNREFUSED:
                    raise RuntimeError("The voice socket already has a listener.")
            path.unlink()

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Set owner-only access at bind and restore the umask before yielding.
            previous_umask = os.umask(0o177)
            try:
                sock.bind(self.socket_path)
            finally:
                os.umask(previous_umask)
            info = path.lstat()
            self._socket_identity = (info.st_dev, info.st_ino)
            self._closing = False
            self._server = await asyncio.get_running_loop().create_unix_server(
                lambda: _IpcProtocol(self._handle_client), sock=sock,
            )
        except BaseException:
            sock.close()
            self._unlink_socket()
            raise
        log.info("ipc_listening", extra={"socket": self.socket_path})

    def _unlink_socket(self) -> None:
        path = Path(self.socket_path)
        try:
            info = path.lstat()
            if (info.st_dev, info.st_ino) == self._socket_identity:
                path.unlink()
        except FileNotFoundError:
            pass
        self._socket_identity = None

    async def stop(self) -> None:
        self._closing = True
        if self._server is not None:
            self._server.close()
        clients = list(self._clients.items())
        for _, writer in clients:
            writer.transport.abort()
        await asyncio.gather(*(task for task, _ in clients), return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()
        self._unlink_socket()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, disconnected: asyncio.Event,
    ) -> None:
        task = asyncio.current_task()
        self._clients[task] = writer
        owns_session = not self._closing and self._active_writer is None
        if owns_session:
            self._active_writer = writer
        workers = []
        try:
            if not owns_session:
                await self._write(writer, {"id": "", "ok": False, "error": "another IPC client owns voice"})
                return
            log.info("ipc_client_connected")
            write_lock = asyncio.Lock()
            workers = [
                asyncio.create_task(disconnected.wait()),
                asyncio.create_task(self._commands(reader, writer, write_lock)),
                asyncio.create_task(self._send_events(writer, write_lock)),
            ]
            done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
            for worker in done:
                worker.result()
        except (OSError, TimeoutError, ValueError):
            log.info("ipc_client_io_ended")
        finally:
            if owns_session:
                writer.transport.abort()
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            try:
                if owns_session:
                    await self.sm.stop()
            finally:
                if owns_session:
                    while not self.sm.events.empty():
                        self.sm.events.get_nowait()
                    self._active_writer = None
                    log.info("ipc_client_disconnected")
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass
                finally:
                    self._clients.pop(task, None)

    async def _commands(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, write_lock: asyncio.Lock,
    ) -> None:
        while line := await reader.readline():
            response = await self._dispatch(line)
            async with write_lock:
                await self._write(writer, response)

    async def _send_events(self, writer: asyncio.StreamWriter, write_lock: asyncio.Lock) -> None:
        while True:
            event = await self.sm.events.get()
            async with write_lock:
                if self.sm.event_is_current(event):
                    await self._write(writer, event.to_dict())

    @staticmethod
    async def _write(writer: asyncio.StreamWriter, msg: dict[str, Any]) -> None:
        writer.write((json.dumps(msg) + "\n").encode())
        async with asyncio.timeout(_WRITE_TIMEOUT_S):
            await writer.drain()

    async def _dispatch(self, line: bytes) -> dict[str, Any]:
        try:
            msg = json.loads(line)
        except (ValueError, RecursionError):
            return {"ok": False, "error": "invalid JSON"}
        if not isinstance(msg, dict):
            return {"ok": False, "error": "request must be a JSON object"}

        req_id = msg.get("id", "")
        action = msg.get("action")
        response = {"id": req_id, "ok": True}
        try:
            if action == "join":
                response["session_id"] = await self._join(msg)
                return response

            owner = self.sm.owner_user_id
            if owner is not None and "owner_user_id" in msg and msg["owner_user_id"] != owner:
                raise ValueError("voice session belongs to a different owner")

            if action == "leave":
                response["was_active"] = await self.sm.stop()
            elif action == "status":
                status = self.sm.status()
                response.update(
                    active_session=status.active_session, uptime_s=status.uptime_s,
                    native_connected=status.native_connected,
                )
            elif action == "audio_in":
                self.sm.push_opus(self._decode_audio(msg))
            elif action == "tool_response":
                response["ok"] = await self._tool_response(msg)
            elif action == "say":
                text = msg.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("say requires non-empty text")
                await self.sm.say(text)
            elif action == "cancel_say":
                response["cancelled"] = await self.sm.cancel_say()
            else:
                raise ValueError(f"unknown action: {action!r}")
        except (ValueError, RuntimeError) as exc:
            return {"id": req_id, "ok": False, "error": str(exc)}
        return response

    async def _join(self, msg: dict[str, Any]) -> str:
        try:
            persona = Persona(**msg["persona"])
            model = ModelConfig(**msg.get("model_config", {}))
            owner = msg["owner_user_id"]
            mode: SessionMode = msg["mode"]
            if mode not in ("call", "speak"):
                raise ValueError("mode must be call or speak")
            if not isinstance(owner, str) or not owner.strip():
                raise ValueError("owner_user_id must be a non-empty string")
            tools = msg.get("tools")
            if tools is not None:
                if not isinstance(tools, list) or any(
                    not isinstance(tool, dict) or not isinstance(tool.get("name"), str)
                    or not tool["name"].strip() for tool in tools
                ):
                    raise ValueError("tools must be a list of named declarations")
                if tools and mode != "call":
                    raise ValueError("tools require call mode")
                if len({tool["name"] for tool in tools}) != len(tools):
                    raise ValueError("tool names must be unique")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad join payload: {exc}") from exc
        return await self.sm.start(persona, model, owner, tools, mode=mode)

    @staticmethod
    def _decode_audio(msg: dict[str, Any]) -> bytes:
        encoded = msg.get("b64")
        if not isinstance(encoded, str):
            raise ValueError("audio_in requires 'b64' string")
        try:
            packet = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("audio_in requires valid base64") from exc
        if not packet:
            raise ValueError("audio_in requires an Opus packet")
        return packet

    async def _tool_response(self, msg: dict[str, Any]) -> bool:
        session_id = msg.get("session_id")
        if session_id is not None and session_id != self.sm.status().active_session:
            raise ValueError("voice session no longer active")
        call_id = msg.get("call_id")
        name = msg.get("name")
        if not isinstance(call_id, str) or not isinstance(name, str):
            raise ValueError("tool_response requires call_id + name")
        response = msg.get("response")
        if not isinstance(response, dict):
            response = {"result": response}
        return await self.sm.push_tool_response(call_id, name, response, session_id=session_id)
