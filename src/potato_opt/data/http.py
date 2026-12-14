"""Small HTTP helper: GET JSON with on-disk cache and retries.

The cache key is a hash of the URL and query parameters, so the same request is never
sent twice (APIs stay happy and runs are reproducible offline).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class FetchError(RuntimeError):
    """Raised when a remote request keeps failing after all retries."""


def cache_key(url: str, params: dict[str, Any]) -> str:
    """Return a stable SHA-256 key for a URL and its query parameters."""
    blob = json.dumps({"url": url, "params": params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def cached_get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    cache_dir: Path,
    *,
    retries: int = 3,
    backoff_s: float = 5.0,
) -> dict[str, Any]:
    """GET ``url`` and return its JSON body, using ``cache_dir`` as a disk cache.

    Args:
        client: The httpx client (injected so tests can use a mock transport).
        url: Endpoint URL.
        params: Query parameters (part of the cache key).
        cache_dir: Directory for cached JSON responses.
        retries: Total attempts for retryable errors (HTTP 429/5xx, network errors).
        backoff_s: Base wait between attempts; doubles after each failure.

    Returns:
        The decoded JSON object.

    Raises:
        FetchError: If every attempt fails or the server returns a non-retryable error.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key(url, params)}.json"
    if path.exists():
        cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cached

    last_error = "no attempt made"
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params)
        except httpx.TransportError as exc:
            last_error = f"network error: {exc.__class__.__name__}"
        else:
            if resp.status_code == httpx.codes.OK:
                data: dict[str, Any] = resp.json()
                path.write_text(json.dumps(data), encoding="utf-8")
                return data
            last_error = f"HTTP {resp.status_code}"
            if resp.status_code not in RETRYABLE_STATUS:
                break
        if attempt < retries - 1:
            time.sleep(backoff_s * (2**attempt))
    msg = f"GET {url} failed after {retries} attempt(s): {last_error}"
    raise FetchError(msg)
