"""Talks to the HTTP API on behalf of the UI. Plain httpx, so tests can pass a TestClient."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

HTTP_OK = 200
HTTP_ACCEPTED = 202


class ApiError(Exception):
    """The API refused or failed a request; the message is safe to show."""


@dataclass
class ApiClient:
    """Minimal client for the optimizer API."""

    http: httpx.Client
    poll_interval_s: float = 1.0
    timeout_s: float = 120.0
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        try:
            return str(response.json().get("detail", response.reason_phrase))
        except ValueError:
            return response.reason_phrase

    def site(self, lat: float, lon: float) -> dict[str, Any]:
        """Soil and climate summary of a point."""
        r = self.http.get(f"/sites/{lat}/{lon}")
        if r.status_code != HTTP_OK:
            raise ApiError(self._detail(r))
        return dict(r.json())

    def start(self, request: dict[str, Any]) -> str:
        """Start an optimization; return its job id."""
        r = self.http.post("/optimize", json=request)
        if r.status_code != HTTP_ACCEPTED:
            raise ApiError(self._detail(r))
        return str(r.json()["job_id"])

    def wait(self, job_id: str, on_status: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Poll until the job finishes; return its result or raise ``ApiError``."""
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            r = self.http.get(f"/jobs/{job_id}")
            if r.status_code != HTTP_OK:
                raise ApiError(self._detail(r))
            job = r.json()
            if on_status:
                on_status(job["status"])
            if job["status"] == "done":
                return dict(job["result"])
            if job["status"] == "failed":
                raise ApiError(job.get("error") or "optimization failed")
            self.sleep(self.poll_interval_s)
        msg = "the optimization is taking too long; try fewer years or a smaller budget"
        raise ApiError(msg)

    def optimize(
        self, request: dict[str, Any], on_status: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        """Start and wait in one call."""
        return self.wait(self.start(request), on_status)
