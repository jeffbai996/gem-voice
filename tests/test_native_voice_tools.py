import aiohttp
import pytest

from gem_voice.agy_guard import decision
from gem_voice.agy_tools import voice_tool_server


@pytest.mark.asyncio
async def test_mcp_uses_call_bearer_and_only_dispatches_declared_tools():
    seen = []
    async def dispatch(name, args):
        seen.append((name, args))
        return {"result": "turquoise"}
    tool = {"name": "lookup", "parameters": {"type": "OBJECT", "properties": {"kind": {"type": "STRING"}}}}
    async with voice_tool_server([tool], dispatch) as config, aiohttp.ClientSession() as client:
        server = config["mcpServers"]["voice"]
        uri, headers = server["serverUrl"], server["headers"]
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        async with client.post(uri, json=req) as res:
            assert res.status == 401
        async with client.post(uri, headers=headers, json=req) as res:
            schema = (await res.json())["result"]["tools"][0]["inputSchema"]
            assert schema == {"type": "object", "properties": {"kind": {"type": "string"}}}
        req.update(method="tools/call", params={"name": "absent"})
        async with client.post(uri, headers=headers, json=req) as res:
            assert "error" in await res.json()
        req["params"] = {"name": "lookup", "arguments": {"kind": "water"}}
        async with client.post(uri, headers=headers, json=req) as res:
            assert (await res.json())["result"]["content"][0]["text"] == "turquoise"
        assert seen == [("lookup", {"kind": "water"})]


@pytest.mark.parametrize("name,args,expected", [
    ("run_command", {}, "deny"),
    ("read_file", {}, "deny"),
    ("call_mcp_tool", {"ServerName": '"voice"'}, "allow"),
    ("call_mcp_tool", {"ServerName": "other"}, "deny"),
    ("mcp_other_lookup", {}, "deny"),
    ("mcp_voice_lookup", {}, "allow"),
])
def test_only_voice_registry_can_execute_host_tools(name, args, expected):
    assert decision({"toolCall": {"name": name, "args": args}}) == expected


def test_voice_hook_executes_with_isolated_python_and_limits_schema_reads(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from gem_voice import agy_guard
    monkeypatch.setenv("HOME", str(tmp_path))
    schemas = tmp_path / ".gemini/antigravity-cli/mcp/voice"
    for path, expected in [(schemas/"lookup.json", "allow"), (tmp_path/"private.json", "deny")]:
        event = {"toolCall": {"name": "read_file", "args": {"Path": json.dumps(str(path))}}}
        result = subprocess.run([sys.executable, "-I", agy_guard.__file__], input=json.dumps(event),
                                text=True, capture_output=True, check=True)
        assert json.loads(result.stdout)["decision"] == expected
