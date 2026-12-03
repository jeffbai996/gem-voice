"""Round trips through the Unix protocol with a fake native CLI."""
import asyncio
import base64

from tests.test_ipc import connect, daemon, join_payload, receive, request, socket_path  # noqa: F401


async def test_duplex_audio_and_session_fenced_tools(daemon, native_transport):
    server, _ = daemon
    async with connect(server.socket_path) as (reader, writer):
        joined = await request(
            reader, writer, "join", **join_payload(), tools=[{"name": "lookup"}],
        )
        call = native_transport.calls[0]
        packet = b"opus packet"
        assert (await request(reader, writer, "audio_in", b64=base64.b64encode(packet).decode()))["ok"]
        assert await asyncio.wait_for(call.inbound.get(), 1) == packet

        call.outbound.put_nowait(b"reply audio")
        event = await receive(reader)
        assert event["event"] == "audio_out"
        assert base64.b64decode(event["b64"]) == b"reply audio"

        tools = native_transport.tool_servers[0]
        result = asyncio.create_task(tools.dispatch("lookup", {"q": "voice"}))
        event = await receive(reader)
        assert event["event"] == "tool_call"
        assert event["session_id"] == joined["session_id"]
        assert event["args"] == {"q": "voice"}
        reply_fields = {"call_id": event["call_id"], "name": event["name"], "response": "result"}
        assert not (await request(reader, writer, "tool_response", session_id="other", **reply_fields))["ok"]
        assert not result.done()
        assert (await request(reader, writer, "tool_response", **reply_fields))["ok"]
        assert await result == {"result": "result"}
        assert not (await request(reader, writer, "tool_response", **reply_fields))["ok"]


async def test_speak_cancel_flush_and_reopen_over_ipc(daemon, native_transport):
    server, _ = daemon
    async with connect(server.socket_path) as (reader, writer):
        joined = await request(reader, writer, "join", **join_payload("speak"))
        assert joined["ok"]
        assert not (await request(reader, writer, "cancel_say"))["cancelled"]
        assert (await request(reader, writer, "say", text="first"))["ok"]
        first = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert await asyncio.wait_for(first.spoken.get(), 1) == "first"
        first.outbound.put_nowait(b"audio")
        assert (await receive(reader))["event"] == "audio_out"

        # Read both messages since event and response delivery share the stream.
        writer.write(b'{"id":"cancel","action":"cancel_say"}\n')
        await writer.drain()
        messages = [await receive(reader), await receive(reader)]
        assert {"id": "cancel", "ok": True, "cancelled": True} in messages
        assert {"event": "audio_flush", "session_id": joined["session_id"]} in messages
        await asyncio.wait_for(first.closed.wait(), 1)
        assert len(native_transport.calls) == 1
        assert (await request(reader, writer, "status"))["active_session"] == joined["session_id"]

        assert (await request(reader, writer, "say", text="second"))["ok"]
        second = await asyncio.wait_for(native_transport.entering.get(), 1)
        assert await asyncio.wait_for(second.spoken.get(), 1) == "second"
        assert second.options["mcp_config"] is None
    await asyncio.wait_for(second.closed.wait(), 1)


async def test_transport_read_failure_ends_session(daemon, native_transport):
    server, _ = daemon
    async with connect(server.socket_path) as (reader, writer):
        joined = await request(reader, writer, "join", **join_payload())
        call = native_transport.calls[0]
        call.outbound.put_nowait(EOFError())
        assert await receive(reader) == {
            "event": "session_ended", "session_id": joined["session_id"], "reason": "transport_error",
        }
        assert call.closed.is_set()
        assert (await request(reader, writer, "status"))["active_session"] is None
