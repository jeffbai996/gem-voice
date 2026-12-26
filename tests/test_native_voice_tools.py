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


def test_guard_rejects_argument_key_shadowing_and_wrong_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    schemas = tmp_path / ".gemini/antigravity-cli/mcp/voice"
    valid_file = str(schemas / "lookup.json")
    valid_dir = str(schemas)
    outside = str(tmp_path / "secret.txt")

    # Exact tool-specific keys work when no sibling alias is present.
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": valid_file}}}) == "allow"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": valid_dir}}}) == "allow"

    # Wrong key for tool must be denied even if value is valid.
    assert decision({"toolCall": {"name": "read_file", "args": {"DirectoryPath": valid_file}}}) == "deny"
    assert decision({"toolCall": {"name": "read_file", "args": {"AbsolutePath": valid_file}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"Path": valid_dir}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"AbsolutePath": valid_dir}}}) == "deny"

    # Any sibling alias key present alongside valid key must be denied (blocks key shadowing).
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": valid_file, "AbsolutePath": outside}}}) == "deny"
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": valid_file, "DirectoryPath": str(tmp_path)}}}) == "deny"
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": valid_file, "AbsolutePath": valid_file}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": valid_dir, "Path": str(tmp_path)}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": valid_dir, "AbsolutePath": valid_dir}}}) == "deny"

    # MCP server key shadowing and wrong alias keys must be denied.
    for tool in ("call_mcp_tool", "list_mcp_tools", "list_resources", "read_resource"):
        assert decision({"toolCall": {"name": tool, "args": {"serverName": "voice"}}}) == "deny"
        assert decision({"toolCall": {"name": tool, "args": {"server": "voice"}}}) == "deny"
        assert decision({"toolCall": {"name": tool, "args": {"ServerName": "voice", "server": "other"}}}) == "deny"
        assert decision({"toolCall": {"name": tool, "args": {"ServerName": "voice", "serverName": "voice"}}}) == "deny"
        assert decision({"toolCall": {"name": tool, "args": {"ServerName": "other"}}}) == "deny"
        assert decision({"toolCall": {"name": tool, "args": {"ServerName": 123}}}) == "deny"
    assert decision({"toolCall": {"name": "read_resource", "args": {}}}) == "deny"
    assert decision({"toolCall": {"name": "call_mcp_tool", "args": {}}}) == "deny"


def test_guard_rejects_relative_paths_regardless_of_hook_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    schemas = tmp_path / ".gemini/antigravity-cli/mcp/voice"
    schemas.mkdir(parents=True)
    (schemas / "lookup.json").write_text("{}")

    # Even if hook CWD is HOME or the schema directory itself, relative paths must be denied.
    monkeypatch.chdir(tmp_path)
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": ".gemini/antigravity-cli/mcp/voice/lookup.json"}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": ".gemini/antigravity-cli/mcp/voice"}}}) == "deny"

    monkeypatch.chdir(schemas)
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": "lookup.json"}}}) == "deny"
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": "./lookup.json"}}}) == "deny"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": "."}}}) == "deny"

    # Absolute paths remain allowed.
    assert decision({"toolCall": {"name": "read_file", "args": {"Path": str(schemas / "lookup.json")}}}) == "allow"
    assert decision({"toolCall": {"name": "list_dir", "args": {"DirectoryPath": str(schemas)}}}) == "allow"


def test_guard_denies_mcp_and_schema_reads_when_tools_disabled(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    from gem_voice import agy_guard

    monkeypatch.setenv("HOME", str(tmp_path))
    schemas = tmp_path / ".gemini/antigravity-cli/mcp/voice"
    cases = [
        {"toolCall": {"name": "mcp_voice_lookup", "args": {}}},
        {"toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "voice"}}},
        {"toolCall": {"name": "list_mcp_tools", "args": {}}},
        {"toolCall": {"name": "list_resources", "args": {"ServerName": "voice"}}},
        {"toolCall": {"name": "read_resource", "args": {"ServerName": "voice"}}},
        {"toolCall": {"name": "read_file", "args": {"Path": str(schemas / "lookup.json")}}},
        {"toolCall": {"name": "list_dir", "args": {"DirectoryPath": str(schemas)}}},
    ]

    monkeypatch.setenv("GEM_VOICE_TOOLS_ENABLED", "0")
    for event in cases:
        assert decision(event) == "deny"
        result = subprocess.run(
            [sys.executable, "-I", agy_guard.__file__],
            input=json.dumps(event),
            env={**os.environ, "HOME": str(tmp_path), "GEM_VOICE_TOOLS_ENABLED": "0"},
            text=True, capture_output=True, check=True,
        )
        assert json.loads(result.stdout)["decision"] == "deny"

    monkeypatch.setenv("GEM_VOICE_TOOLS_ENABLED", "1")
    for event in cases:
        assert decision(event) == "allow"


def test_guard_main_fails_closed_with_exit_zero_on_symlink_loop_and_bad_input(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    from gem_voice import agy_guard

    monkeypatch.setenv("HOME", str(tmp_path))
    schemas = tmp_path / ".gemini/antigravity-cli/mcp/voice"
    schemas.mkdir(parents=True)
    loop = schemas / "loop.json"
    loop.symlink_to(loop)

    # Direct decision() returns deny cleanly on symlink loop.
    loop_event = {"toolCall": {"name": "read_file", "args": {"Path": str(loop)}}}
    assert decision(loop_event) == "deny"

    # Subprocess hook always exits 0 with decision=deny and reason on crashes/malformed input.
    env = {**os.environ, "HOME": str(tmp_path), "GEM_VOICE_TOOLS_ENABLED": "1"}
    payloads = [
        json.dumps(loop_event).encode(),
        (b"[" * 4000) + (b"]" * 4000),  # RecursionError in json.load
        b"\xff\xfe\xfd",               # UnicodeDecodeError on stdin
        b"{broken json",               # JSONDecodeError
        b"",                           # empty stdin
        b"null",                       # non-dict top-level JSON
    ]
    for raw in payloads:
        result = subprocess.run(
            [sys.executable, "-I", agy_guard.__file__],
            input=raw, env=env, capture_output=True,
        )
        assert result.returncode == 0
        parsed = json.loads(result.stdout.decode())
        assert parsed["decision"] == "deny"
        assert parsed.get("reason")
