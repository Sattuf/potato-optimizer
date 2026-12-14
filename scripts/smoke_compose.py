"""Smoke test for a running ``docker compose`` stack: site summary + one optimization.

Standard library only, so it runs on a bare CI machine::

    python3 scripts/smoke_compose.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from typing import Any

BASE = "http://127.0.0.1:8000"
TIMEOUT_S = 300
POLL_S = 2
AL_GHAB = {"lat": 35.6, "lon": 36.36}


def call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET (or POST ``body``) and decode the JSON answer."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(  # noqa: S310 - fixed local URL
        BASE + path, data=data, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - fixed local URL
        return dict(json.load(r))


def main() -> int:
    """Check the site endpoint, run one optimization, print the plan."""
    site = call(f"/sites/{AL_GHAB['lat']}/{AL_GHAB['lon']}")
    print("climate:", site["climate"], "| surrogate:", site["surrogate_available"])
    job = call("/optimize", {**AL_GHAB, "years": 3, "n_evals": 200})
    start = time.monotonic()
    state: dict[str, Any] = {}
    while time.monotonic() - start < TIMEOUT_S:
        state = call(f"/jobs/{job['job_id']}")
        if state["status"] in {"done", "failed"}:
            break
        time.sleep(POLL_S)
    print(json.dumps(state, indent=1))
    if state.get("status") != "done":
        return 1
    print(f"plan in {time.monotonic() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
