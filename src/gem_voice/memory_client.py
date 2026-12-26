"""Optional HTTP client for fetching context snippets from an external memory store.

The store is a black box that exposes GET ?q=<query> returning JSON
{"snippets": ["...", "..."]}. If the URL is unset, all fetches no-op.

Network, parse and status errors return an empty list of snippets.
"""
from __future__ import annotations

import asyncio
import logging

import httpx

log = logging.getLogger(__name__)


async def fetch_context(
    query: str,
    base_url: str | None,
    timeout_s: float,
    top_k: int = 5,
) -> list[str]:
    """Fetch up to top_k context snippets for the query. Returns [] on any failure."""
    if not base_url:
        return []

    try:
        parsed = httpx.URL(base_url)
        params = (
            parsed.params.merge({"q": query, "top_k": top_k})
            if parsed.query
            else {"q": query, "top_k": top_k}
        )
        async with asyncio.timeout(timeout_s):
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(base_url, params=params)
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL) as e:
        log.warning("memory_store_request_failed", extra={"error": type(e).__name__})
        return []

    if resp.status_code != 200:
        log.warning("memory_store_non_200", extra={"status": resp.status_code})
        return []

    try:
        data = resp.json()
    except (ValueError, RecursionError) as e:
        log.warning("memory_store_parse_failed", extra={"error": type(e).__name__})
        return []
    snippets = data.get("snippets") if isinstance(data, dict) else None
    return [str(s) for s in snippets[:top_k]] if isinstance(snippets, list) else []
