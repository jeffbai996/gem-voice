"""A call-scoped MCP endpoint for the parent bot's authorized tool registry."""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import hmac
import secrets
import socket
from typing import Any

from aiohttp import web


def _schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: _schema(v) for k, v in value.items()}
    if isinstance(result.get("type"), str):
        result["type"] = result["type"].lower()
    return result


@asynccontextmanager
async def voice_tool_server(
    tools: list[dict] | None, dispatch: Callable[[str, dict], Awaitable[dict]],
) -> AsyncIterator[dict]:
    if not tools:
        yield {"mcpServers": {}}
        return
    catalog = {
        item["name"]: {
            "name": item["name"], "description": item.get("description", ""),
            "inputSchema": _schema(item.get("parametersJsonSchema") or item.get("parameters")
                                   or {"type": "object", "properties": {}}),
        } for item in tools
    }
    bearer = "Bearer " + secrets.token_urlsafe(32)

    async def handle(request: web.Request) -> web.Response:
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), bearer.encode()):
            raise web.HTTPUnauthorized()
        if request.headers.get("Origin"):
            raise web.HTTPForbidden()
        try:
            msg = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise web.HTTPBadRequest()
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise web.HTTPBadRequest()
        method = msg.get("method")
        if "id" not in msg:
            return web.Response(status=202)
        params = msg.get("params") or {}
        reply = {"jsonrpc": "2.0", "id": msg["id"]}
        if not isinstance(params, dict):
            return web.json_response({**reply, "error": {"code": -32602, "message": "Invalid parameters."}})
        if method == "initialize":
            supported = ("2025-11-25", "2025-06-18", "2025-03-26")
            version = params.get("protocolVersion")
            result = {"protocolVersion": version if version in supported else supported[0],
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "voice", "version": "1"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": list(catalog.values())}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or name not in catalog or not isinstance(args, dict):
                return web.json_response({**reply, "error": {"code": -32602, "message": "Invalid tool request."}})
            try:
                response = await dispatch(name, args)
            except Exception:
                result = {"isError": True, "content": [{"type": "text", "text": "Tool execution failed."}]}
            else:
                result = {"content": [{"type": "text", "text": str(response.get("result", response.get("error", response)))}]}
                if "error" in response:
                    result["isError"] = True
        else:
            return web.json_response({**reply, "error": {"code": -32601, "message": "Unknown method."}})
        return web.json_response({**reply, "result": result})

    app = web.Application(client_max_size=1024*1024)
    app.router.add_post("/mcp", handle)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
    await runner.setup()
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            site = web.SockSite(runner, sock)
            await site.start()
            try:
                yield {"mcpServers": {"voice": {"serverUrl": f"http://127.0.0.1:{port}/mcp",
                                                 "headers": {"Authorization": bearer}}}}
            finally:
                await site.stop()
    finally:
        await runner.cleanup()
