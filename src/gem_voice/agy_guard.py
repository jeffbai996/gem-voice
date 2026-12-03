"""Antigravity PreToolUse hook for dedicated Discord voice conversations."""
import json
from pathlib import Path
import sys


def decision(event: dict) -> str:
    call = event.get("toolCall") or {}
    name = call.get("name", "")
    args = call.get("args") or {}
    if name in ("read_file", "list_dir"):
        raw = args.get("Path") or args.get("DirectoryPath") or args.get("AbsolutePath")
        if not isinstance(raw, str):
            return "deny"
        candidate = Path(raw.strip('"')).resolve()
        schemas = (Path.home() / ".gemini/antigravity-cli/mcp/voice").resolve()
        if name == "list_dir" and candidate == schemas:
            return "allow"
        if name == "read_file" and candidate.parent == schemas and candidate.suffix == ".json":
            return "allow"
        return "deny"
    if name.startswith("mcp_voice_"):
        return "allow"
    server = args.get("ServerName") or args.get("serverName") or args.get("server")
    if name in ("call_mcp_tool", "list_mcp_tools", "list_resources", "read_resource") and isinstance(server, str):
        return "allow" if server.strip('"') == "voice" else "deny"
    if name in ("list_mcp_tools", "list_resources", "list_permissions", "search_tools", "notify_user"):
        return "allow"
    return "deny"


if __name__ == "__main__":
    try:
        answer = decision(json.load(sys.stdin))
    except (AttributeError, KeyError, TypeError, ValueError):
        answer = "deny"
    print(json.dumps({"decision": answer,
                      **({"reason": "This session can only use the Discord caller's voice tools."}
                         if answer == "deny" else {})}))
