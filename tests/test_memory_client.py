"""Tests for the optional memory store HTTP client."""
import pytest
import httpx
from unittest.mock import patch

from gem_voice.memory_client import fetch_context


@pytest.mark.asyncio
async def test_no_url_returns_empty():
    result = await fetch_context("anything", base_url=None, timeout_s=1.0)
    assert result == []


@pytest.mark.asyncio
async def test_empty_url_returns_empty():
    result = await fetch_context("anything", base_url="", timeout_s=1.0)
    assert result == []


@pytest.mark.asyncio
async def test_fetches_and_parses():
    captured_calls = []

    async def fake_get(self, url, **kwargs):
        captured_calls.append((url, kwargs.get("params")))
        return httpx.Response(200, json={"snippets": ["one", "two", "three"]})

    with patch.object(httpx.AsyncClient, "get", fake_get):
        result = await fetch_context("hello", base_url="http://example.com/m", timeout_s=1.0)
    assert result == ["one", "two", "three"]
    assert captured_calls == [("http://example.com/m", {"q": "hello", "top_k": 5})]


@pytest.mark.asyncio
async def test_base_url_with_existing_query_params_merges_without_double_question_mark():
    seen_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(request.url)
        return httpx.Response(200, json={"snippets": ["matched"]})

    real_client = httpx.AsyncClient

    def client_with_transport(*args, **kwargs):
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    with patch("gem_voice.memory_client.httpx.AsyncClient", client_with_transport):
        result = await fetch_context(
            "a&b?c",
            base_url="http://example.com/m?mode=fast&key=example_key_value",
            timeout_s=1.0,
            top_k=3,
        )

    assert result == ["matched"]
    assert len(seen_urls) == 1
    wire_url = seen_urls[0]
    assert str(wire_url).count("?") == 1
    assert wire_url.params["mode"] == "fast"
    assert wire_url.params["key"] == "example_key_value"
    assert wire_url.params["q"] == "a&b?c"
    assert wire_url.params["top_k"] == "3"


@pytest.mark.asyncio
async def test_failures_log_only_exception_type_not_url_token_or_query(caplog):
    import logging

    async def fake_connect_error(self, url, **kwargs):
        raise httpx.ConnectError(
            "failed GET http://example.com/m?key=example_key_value&q=private_user_query"
        )

    with caplog.at_level(logging.WARNING, logger="gem_voice.memory_client"):
        with patch.object(httpx.AsyncClient, "get", fake_connect_error):
            assert await fetch_context(
                "private_user_query",
                base_url="http://example.com/m?key=example_key_value",
                timeout_s=1.0,
            ) == []

    req_warnings = [r for r in caplog.records if r.getMessage() == "memory_store_request_failed"]
    assert len(req_warnings) == 1
    assert req_warnings[0].error == "ConnectError"
    assert "example_key_value" not in str(req_warnings[0].__dict__)
    assert "private_user_query" not in str(req_warnings[0].__dict__)
    assert "example.com" not in str(req_warnings[0].__dict__)

    caplog.clear()

    async def fake_bad_json(self, url, **kwargs):
        return httpx.Response(200, content=b"not-json-private_body_snippet")

    with caplog.at_level(logging.WARNING, logger="gem_voice.memory_client"):
        with patch.object(httpx.AsyncClient, "get", fake_bad_json):
            assert await fetch_context("q", base_url="http://example.com/m", timeout_s=1.0) == []

    parse_warnings = [r for r in caplog.records if r.getMessage() == "memory_store_parse_failed"]
    assert len(parse_warnings) == 1
    assert parse_warnings[0].error == "JSONDecodeError"
    assert "private_body_snippet" not in str(parse_warnings[0].__dict__)


@pytest.mark.asyncio
async def test_http_error_returns_empty():
    async def fake_get(self, url, **kwargs):
        return httpx.Response(500, text="server error")

    with patch.object(httpx.AsyncClient, "get", fake_get):
        result = await fetch_context("q", base_url="http://example.com/m", timeout_s=1.0)
    assert result == []


@pytest.mark.asyncio
async def test_timeout_returns_empty():
    async def fake_get(self, url, **kwargs):
        raise httpx.TimeoutException("timed out")

    with patch.object(httpx.AsyncClient, "get", fake_get):
        result = await fetch_context("q", base_url="http://example.com/m", timeout_s=0.1)
    assert result == []


@pytest.mark.asyncio
async def test_malformed_response_returns_empty():
    async def fake_get(self, url, **kwargs):
        return httpx.Response(200, json={"unexpected_key": "x"})

    with patch.object(httpx.AsyncClient, "get", fake_get):
        result = await fetch_context("q", base_url="http://example.com/m", timeout_s=1.0)
    assert result == []
