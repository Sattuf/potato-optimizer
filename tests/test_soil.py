from typing import Any

import pandera.errors
import pytest

from potato_opt.data import soil as s
from potato_opt.data.schemas import SoilSchema


def test_parse_soilgrids_units(soil_payload: dict[str, Any]) -> None:
    df = s.parse_soilgrids(soil_payload)
    assert len(df) == 6
    assert list(df["depth_top_cm"]) == [0, 5, 15, 30, 60, 100]
    # clay mapped 382 g/kg with d_factor 10 -> 38.2 %
    assert df.loc[0, "clay_pct"] == pytest.approx(38.2)
    # bdod mapped 142 cg/cm3 with d_factor 100 -> 1.42 kg/dm3
    assert df.loc[0, "bdod_kg_dm3"] == pytest.approx(1.42)
    SoilSchema.validate(df)


def test_null_values_raise(soil_payload: dict[str, Any]) -> None:
    soil_payload["properties"]["layers"][1]["depths"][0]["values"]["mean"] = None
    with pytest.raises(s.NoSoilDataError):
        s.parse_soilgrids(soil_payload)


def test_schema_rejects_texture_not_summing(soil_payload: dict[str, Any]) -> None:
    df = s.parse_soilgrids(soil_payload)
    df.loc[0, "sand_pct"] = 90.0
    with pytest.raises(pandera.errors.SchemaError):
        SoilSchema.validate(df)


def test_schema_rejects_non_contiguous_layers(soil_payload: dict[str, Any]) -> None:
    df = s.parse_soilgrids(soil_payload).drop(index=2).reset_index(drop=True)
    with pytest.raises(pandera.errors.SchemaError):
        SoilSchema.validate(df)
