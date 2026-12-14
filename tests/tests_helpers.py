"""Helpers shared by API and UI tests (imported, not collected)."""

from pathlib import Path

from potato_opt.config import ApiConfig, load_yaml_model

ROOT = Path(__file__).resolve().parents[1]


def api_config(tmp_path: Path, **limits: int) -> ApiConfig:
    cfg = load_yaml_model(ROOT / "configs/api.yaml", ApiConfig)
    surrogate = cfg.surrogate.model_copy(
        update={"site": ROOT / cfg.surrogate.site, "models_dir": tmp_path / "no_models"}
    )
    return cfg.model_copy(
        update={
            "cultivar": ROOT / cfg.cultivar,
            "prices": ROOT / cfg.prices,
            "optimize_base": ROOT / cfg.optimize_base,
            "surrogate": surrogate,
            "limits": cfg.limits.model_copy(update=limits),
        }
    )
