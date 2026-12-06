"""Shared pytest fixtures and global setup."""
import pytest


@pytest.fixture(scope="session", autouse=True)
def _load_opus():
    """Load libopus once per test session.

    discord.py needs an explicit path on macOS where libopus isn't on the
    default ctypes search path. Linux/CI typically auto-loads — discord.opus
    falls back gracefully if load_opus() is called with a name that doesn't
    resolve.
    """
    import discord.opus as opus
    if opus.is_loaded():
        return
    for candidate in (
        "/opt/homebrew/lib/libopus.dylib",  # macOS arm64 homebrew
        "/usr/local/lib/libopus.dylib",      # macOS x86_64 homebrew
        "libopus.so.0",                       # most Linux
        "libopus",                            # last resort
    ):
        try:
            opus.load_opus(candidate)
            if opus.is_loaded():
                return
        except OSError:
            continue
    # Don't fail collection — individual tests that need opus will fail clearly.


@pytest.fixture
def native_transport(monkeypatch):
    """Expose controllable CLI and MCP contexts without external processes."""
    import asyncio
    import sys
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    class FakeCall:
        def __init__(self, options):
            self.options = options
            self.inbound = asyncio.Queue()
            self.outbound = asyncio.Queue()
            self.spoken = asyncio.Queue()
            self.reading = asyncio.Event()
            self.closing = asyncio.Event()
            self.closed = asyncio.Event()
            self.hold_close = None
            self.read_cancelled = False
            self.speech_done = asyncio.Event()
            self.needs_recycle = False
            self.read_error = None

        async def send_opus(self, packet):
            self.inbound.put_nowait(packet)

        async def receive_opus(self):
            self.reading.set()
            try:
                frame = await self.outbound.get()
            except asyncio.CancelledError:
                self.read_cancelled = True
                raise
            if isinstance(frame, Exception):
                raise frame
            return frame

        async def read_aloud(self, text):
            self.spoken.put_nowait(text)
            await self.speech_done.wait()
            if self.read_error is not None:
                raise self.read_error

    transport = SimpleNamespace(
        calls=[], entering=asyncio.Queue(), allow_open=None, open_error=None,
        open_errors=[], tool_servers=[], mcp_config={"test_tools": {}},
    )

    @asynccontextmanager
    async def open_agy_call(workspace, *, persona, voice, duplex, mcp_config, passage=None, speak=False,
                            model=None, effort=None, accent=None):
        call = FakeCall(dict(
            workspace=workspace, persona=persona, voice=voice, duplex=duplex, mcp_config=mcp_config,
            passage=passage, speak=speak, model=model, effort=effort, accent=accent,
        ))
        transport.calls.append(call)
        transport.entering.put_nowait(call)
        try:
            if transport.allow_open is not None:
                await transport.allow_open.wait()
            if transport.open_errors:
                err = transport.open_errors.pop(0)
                if err is not None:
                    raise err
            if transport.open_error is not None:
                raise transport.open_error
            yield call
        finally:
            call.closing.set()
            if call.hold_close is not None:
                await call.hold_close.wait()
            call.closed.set()

    @asynccontextmanager
    async def voice_tool_server(tools, dispatch):
        server = SimpleNamespace(tools=tools, dispatch=dispatch, closed=asyncio.Event())
        transport.tool_servers.append(server)
        try:
            yield transport.mcp_config
        finally:
            server.closed.set()

    monkeypatch.setattr("gem_voice.session.open_agy_call", open_agy_call)
    monkeypatch.setitem(sys.modules, "gem_voice.agy_tools", SimpleNamespace(voice_tool_server=voice_tool_server))
    return transport
