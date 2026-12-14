import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from potato_opt.data import fetch, http
from potato_opt.data.schemas import SoilSchema, WeatherSchema


def _transport(
    power: dict[str, Any], soil: dict[str, Any], calls: list[str]
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if "power.larc.nasa.gov" in request.url.host:
            return httpx.Response(200, json=power)
        if "isric.org" in request.url.host:
            return httpx.Response(200, json=soil)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_cached_get_json_hits_network_once(tmp_path: Path) -> None:
    calls: list[str] = []
    transport = httpx.MockTransport(
        lambda r: calls.append("x") or httpx.Response(200, json={"a": 1})
    )
    with httpx.Client(transport=transport) as client:
        a = http.cached_get_json(client, "https://example.org/x", {"q": "1"}, tmp_path)
        b = http.cached_get_json(client, "https://example.org/x", {"q": "1"}, tmp_path)
    assert a == b == {"a": 1}
    assert len(calls) == 1


def test_cached_get_json_retries_then_fails(tmp_path: Path) -> None:
    calls: list[int] = []
    transport = httpx.MockTransport(lambda r: calls.append(1) or httpx.Response(503))
    with httpx.Client(transport=transport) as client, pytest.raises(http.FetchError):
        http.cached_get_json(client, "https://example.org/y", {}, tmp_path, retries=3, backoff_s=0)
    assert len(calls) == 3


def test_fetch_site_end_to_end(
    tmp_path: Path, root: Path, power_payload: dict[str, Any], soil_payload: dict[str, Any]
) -> None:
    calls: list[str] = []
    with httpx.Client(transport=_transport(power_payload, soil_payload, calls)) as client:
        paths = fetch.fetch_site(
            root / "configs/sites/al_ghab.yaml",
            out_dir=tmp_path / "processed",
            cache_dir=tmp_path / "cache",
            quick=True,
            client=client,
        )
    weather = pd.read_parquet(paths["weather"])
    soil = pd.read_parquet(paths["soil"])
    WeatherSchema.validate(weather)
    SoilSchema.validate(soil)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    assert meta["site"]["name"] == "al_ghab"
    assert meta["site"]["placeholder"] is True
    assert meta["weather"]["rows"] == len(weather)


@pytest.mark.network
def test_live_power_one_month(tmp_path: Path) -> None:
    from datetime import date

    from potato_opt.data import weather as w

    with httpx.Client(timeout=60) as client:
        payload = w.fetch_power(client, 35.6, 36.36, date(2020, 6, 1), date(2020, 6, 30), tmp_path)
    df, _ = w.parse_power(payload)
    assert len(df) == 30
