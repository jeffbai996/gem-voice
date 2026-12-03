"""Unix NDJSON validation, owner binding and socket lifecycle."""
import asyncio
import json
import os
import stat
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from gem_voice.ipc_server import IpcServer
from gem_voice.session import Session
from gem_voice.types import Config


@pytest.fixture
def socket_path():
    # Keep paths within AF_UNIX limits on Linux and macOS.
    with tempfile.TemporaryDirectory(prefix="gv-", dir="/tmp") as directory:
        yield str(Path(directory) / "voice.sock")


@pytest.fixture
async def daemon(socket_path, tmp_path, native_transport):
    session = Session(Config(tmp_path))
    server = IpcServer(socket_path, session)
    await server.start()
    try:
        yield server, session
    finally:
        await server.stop()


@asynccontextmanager
async def connect(socket_path):
    reader, writer = await asyncio.open_unix_connection(socket_path)
    try:
        yield reader, writer
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except ConnectionResetError:
            pass


async def receive(reader):
    return json.loads(await asyncio.wait_for(reader.readline(), 1))


async def request(reader, writer, action, **payload):
    writer.write((json.dumps({"id": "req", "action": action, **payload}) + "\n").encode())
    await writer.drain()
    while True:
        reply = await receive(reader)
        if reply.get("id") == "req":
            return reply


def join_payload(mode="call", owner="alice"):
    return {
        "mode": mode, "owner_user_id": owner, "persona": {"name": "P", "system_prompt": "Be P"},
    }


async def test_socket_is_private_and_removed_on_stop(daemon):
    server, _ = daemon
    path = Path(server.socket_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_ISSOCK(path.stat().st_mode)
    await server.stop()
    assert not path.exists()


async def test_refuses_to_unlink_regular_file(socket_path, tmp_path):
    path = Path(socket_path)
    path.write_text("keep this")
    server = IpcServer(socket_path, Session(Config(tmp_path)))
    with pytest.raises(RuntimeError, match="refusing to replace"):
        await server.start()
    await server.stop()
    assert path.read_text() == "keep this"


async def test_join_status_leave_and_owner_binding(daemon, native_transport):
    server, session = daemon
    async with connect(server.socket_path) as (reader, writer):
        idle = await request(reader, writer, "status")
        assert idle["active_session"] is None
        assert idle["native_connected"] is False

        joined = await request(
            reader, writer, "join", **join_payload(),
            model_config={"voice": "Cleo", "interrupt": False},
        )
        assert joined["ok"]
        assert session.owner_user_id == "alice"
        assert native_transport.calls[0].options["voice"] == "Cleo"
        status = await request(reader, writer, "status")
        assert status["active_session"] == joined["session_id"]
        assert status["native_connected"] is True

        conflicting = await request(reader, writer, "join", **join_payload(owner="bob"))
        assert not conflicting["ok"]
        assert not (await request(reader, writer, "leave", owner_user_id="bob"))["ok"]

        async with connect(server.socket_path) as (second_reader, _):
            rejection = await receive(second_reader)
            assert not rejection["ok"]
            assert session.owner_user_id == "alice"

        left = await request(reader, writer, "leave")
        assert left == {"id": "req", "ok": True, "was_active": True}
        assert native_transport.calls[0].closed.is_set()
        assert (await request(reader, writer, "leave"))["was_active"] is False

        assert (await request(reader, writer, "join", **join_payload("speak", "bob")))["ok"]
        assert session.owner_user_id == "bob"


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": None}, {"mode": "video"}, {"owner_user_id": "  "}, {"owner_user_id": 123},
        {"persona": {}}, {"persona": {"name": "P", "system_prompt": 123}},
        {"model_config": {"model": "old-model"}}, {"model_config": {"interrupt": "false"}},
        {"tools": {}}, {"tools": [{}]}, {"mode": "speak", "tools": [{"name": "lookup"}]},
    ],
)
async def test_rejects_bad_join(daemon, native_transport, overrides):
    server, _ = daemon
    async with connect(server.socket_path) as (reader, writer):
        reply = await request(reader, writer, "join", **(join_payload() | overrides))
        assert not reply["ok"]
        assert "bad join payload" in reply["error"]
        assert not native_transport.calls


async def test_bad_requests_do_not_end_the_connection(daemon):
    server, _ = daemon
    async with connect(server.socket_path) as (reader, writer):
        for message in (b"{invalid}\n", b"[]\n", b"\xff\n"):
            writer.write(message)
            await writer.drain()
            assert not (await receive(reader))["ok"]

        for action in ("think", "video_in"):
            reply = await request(reader, writer, action)
            assert not reply["ok"]
            assert "unknown action" in reply["error"]
        for payload in ({}, {"b64": "not valid!"}, {"b64": ""}):
            reply = await request(reader, writer, "audio_in", **payload)
            assert not reply["ok"]
        assert not (await request(reader, writer, "say", text="hi"))["ok"]
        assert (await request(reader, writer, "status"))["ok"]


@pytest.mark.parametrize("server_shutdown", [False, True])
async def test_disconnect_and_shutdown_cancel_pending_join(daemon, native_transport, server_shutdown):
    server, session = daemon
    native_transport.allow_open = asyncio.Event()
    async with connect(server.socket_path) as (reader, writer):
        payload = {"id": "join", "action": "join", **join_payload(), "tools": [{"name": "lookup"}]}
        writer.write((json.dumps(payload) + "\n").encode())
        await writer.drain()
        call = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert session.owner_user_id == "alice"
        assert session.status().active_session is None
        if server_shutdown:
            await asyncio.wait_for(server.stop(), 1)
            assert not os.path.exists(server.socket_path)
            assert await asyncio.wait_for(reader.read(), 1) == b""
        else:
            writer.close()
            await writer.wait_closed()
        await asyncio.wait_for(call.closed.wait(), 1)
        assert native_transport.tool_servers[0].closed.is_set()
    await server.stop()
    assert session.owner_user_id is None
    assert not server._clients
