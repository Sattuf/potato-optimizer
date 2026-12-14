"""Task 1 acceptance: the repository skeleton exists and the package imports."""

import importlib
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DIRS = [
    "data/raw",
    "data/processed",
    "data/simulations",
    "src/potato_opt/data",
    "src/potato_opt/sim",
    "src/potato_opt/calibrate",
    "src/potato_opt/optimize",
    "src/potato_opt/surrogate",
    "src/potato_opt/api",
    "app",
    "experiments",
    "configs/sites",
    "configs/cultivars",
    "configs/prices",
    "configs/experiments",
    "tests",
]

SUBPACKAGES = ["data", "sim", "calibrate", "optimize", "surrogate", "api"]


@pytest.mark.parametrize("rel", REQUIRED_DIRS)
def test_required_directory_exists(rel: str) -> None:
    assert (ROOT / rel).is_dir(), f"missing directory: {rel}"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"potato_opt.{name}")
    assert module.__doc__, f"potato_opt.{name} needs a module docstring"


def test_package_version_matches_pyproject() -> None:
    import potato_opt

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert potato_opt.__version__ == meta["project"]["version"]


def test_all_dependencies_are_pinned() -> None:
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = list(meta["project"]["dependencies"])
    for extra in meta["project"].get("optional-dependencies", {}).values():
        deps.extend(extra)
    unpinned = [d for d in deps if "==" not in d]
    assert not unpinned, f"unpinned dependencies: {unpinned}"


def test_env_file_is_ignored_and_example_exists() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in gitignore
    assert (ROOT / ".env.example").is_file()
