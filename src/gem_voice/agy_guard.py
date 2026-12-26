"""Antigravity PreToolUse hook for dedicated Discord voice conversations."""
from contextlib import suppress
import json
import os
from pathlib import Path
import sys

_PATH_ALIAS_KEYS = frozenset({"path", "directorypath", "absolutepath"})
_SERVER_ALIAS_KEYS = frozenset({"servername", "server"})


def _tools_enabled() -> bool:
    raw = os.environ.get("GEM_VOICE_TOOLS_ENABLED")
    return True if raw is None else raw == "1"


def _unquote(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except ValueError:
            return None
        return decoded if isinstance(decoded, str) else None
    return value


def _has_sibling_alias(args: dict, expected_key: str, aliases: frozenset[str]) -> bool:
    for key in args:
        if key != expected_key and isinstance(key, str) and key.lower() in aliases:
            return True
    return False


def decision(event: dict) -> str:
    if not isinstance(event, dict):
        return "deny"
    call = event.get("toolCall")
    if not isinstance(call, dict):
        return "deny"
    name = call.get("name")
    if not isinstance(name, str) or not name:
        return "deny"
    raw_args = call.get("args")
    if raw_args is None:
        args: dict = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return "deny"

    tools_enabled = _tools_enabled()

    if name in ("read_file", "list_dir"):
        if not tools_enabled:
            return "deny"
        expected_key = "Path" if name == "read_file" else "DirectoryPath"
        if _has_sibling_alias(args, expected_key, _PATH_ALIAS_KEYS):
            return "deny"
        raw = _unquote(args.get(expected_key))
        if not raw or "\x00" in raw:
            return "deny"
        path_obj = Path(raw)
        if not path_obj.is_absolute():
            return "deny"
        try:
            candidate = path_obj.resolve()
            schemas = (Path.home() / ".gemini/antigravity-cli/mcp/voice").resolve()
        except (OSError, RuntimeError, ValueError):
            return "deny"
        if name == "list_dir" and candidate == schemas:
            return "allow"
        if name == "read_file" and candidate.parent == schemas and candidate.suffix == ".json":
            return "allow"
        return "deny"

    if name.startswith("mcp_voice_"):
        return "allow" if tools_enabled else "deny"

    if name in ("call_mcp_tool", "list_mcp_tools", "list_resources", "read_resource"):
        if not tools_enabled:
            return "deny"
        if _has_sibling_alias(args, "ServerName", _SERVER_ALIAS_KEYS):
            return "deny"
        if "ServerName" in args:
            server = _unquote(args["ServerName"])
            return "allow" if server == "voice" else "deny"
        return "allow" if name in ("list_mcp_tools", "list_resources") else "deny"

    if name in ("list_permissions", "search_tools", "notify_user"):
        return "allow"
    return "deny"


def _emit(answer: str) -> None:
    payload = {"decision": answer}
    if answer == "deny":
        payload["reason"] = "This session can only use the Discord caller's voice tools."
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        answer = decision(json.load(sys.stdin))
    except BaseException:
        answer = "deny"
    try:
        _emit(answer)
    except BaseException:
        with suppress(BaseException):
            sys.stdout.write('{"decision":"deny","reason":"Hook evaluation failed."}\n')
            sys.stdout.flush()
    sys.exit(0)
