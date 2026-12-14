from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from potato_opt.config import SiteConfig, load_site, load_yaml_model
from potato_opt.field_data import LocalSite


def test_all_site_configs_load(root: Path) -> None:
    """Every site file is either a project site config or an owner's field-site file."""
    files = sorted((root / "configs" / "sites").glob("*.yaml"))
    assert files, "at least one site config is required"
    for f in files:
        raw = yaml.safe_load(f.read_text(encoding="utf-8"))
        if "site_id" in raw:  # the owner's format (task 13), read by potato_opt.field_data
            assert load_yaml_model(f, LocalSite).site_id == f.stem
        else:
            assert load_site(f).name == f.stem


def _site_dict(root: Path) -> dict:
    return yaml.safe_load((root / "configs/sites/al_ghab.yaml").read_text(encoding="utf-8"))


def test_invalid_latitude_rejected(root: Path) -> None:
    raw = _site_dict(root)
    raw["lat"] = 123.0
    with pytest.raises(ValidationError):
        SiteConfig.model_validate(raw)


def test_unknown_key_rejected(root: Path) -> None:
    raw = _site_dict(root)
    raw["surprise"] = 1
    with pytest.raises(ValidationError):
        SiteConfig.model_validate(raw)


def test_reversed_years_rejected(root: Path) -> None:
    raw = _site_dict(root)
    raw["weather"]["end_year"] = raw["weather"]["start_year"] - 1
    with pytest.raises(ValidationError):
        SiteConfig.model_validate(raw)
