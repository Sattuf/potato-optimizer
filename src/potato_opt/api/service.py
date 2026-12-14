"""What the API does, independent of HTTP: fetch sites, run optimizations, track jobs.

Kept apart from ``main.py`` so it can be tested (and later moved to a worker queue such as
RQ/Celery) without touching the web layer. See ``docs/adr/0002-api-jobs.md``.
"""

from __future__ import annotations

import functools
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

from potato_opt.api.schemas import (
    ClimateOut,
    EvaluationOut,
    JobOut,
    NDoseOut,
    OptimizeRequest,
    OptimizeResult,
    PlanOut,
    SiteOut,
    SoilLayerOut,
    YieldTargetsOut,
)
from potato_opt.config import (
    ApiConfig,
    CultivarConfig,
    FarmConstraints,
    OptimizeConfig,
    PricesConfig,
    SiteConfig,
    YieldTargets,
    load_cultivar,
    load_prices,
    load_site,
    load_yaml_model,
)
from potato_opt.data.fetch import fetch_site_data
from potato_opt.data.site import Site
from potato_opt.optimize.evaluate import AquaCropEvaluator, Evaluation, Evaluator
from potato_opt.optimize.problem import (
    CONSTRAINT_NAMES,
    TARGET_NAMES,
    PlanProblem,
    constraint_values,
    decode,
    target_values,
)
from potato_opt.optimize.single import run_pymoo_de, run_pymoo_pso
from potato_opt.sim.aquacrop_sim import planting_date, simulate
from potato_opt.sim.models import Plan

if TYPE_CHECKING:
    from potato_opt.surrogate.model import Surrogate

log = logging.getLogger("potato_opt.api")

EARTH_RADIUS_KM = 6371.0
# What each goal asks the optimizer for (see ``objective_value``).
GOAL_OBJECTIVE = {
    "mean_profit": "mean_profit",
    "p10_profit": "p10_profit",
    "min_cost": "mean_cost",
    "max_yield": "mean_yield",
}
# Plain words for each constraint the verified plan may miss.
UNMET_LABELS = {
    "water": "water quota",
    "cost": "budget",
    "nitrogen": "nitrogen cap",
    "mean_yield": "average yield target",
    "p10_yield": "bad-year yield target",
}
# Share of the evaluation budget spent on the cost tie-break of the highest-yield goal.
TIE_BREAK_BUDGET_SHARE = 0.5
DAYS_PER_YEAR_MIN = 365


class ServiceError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, public_message: str, status_code: int) -> None:
        """Store a user-facing message and HTTP status."""
        super().__init__(public_message)
        self.public_message = public_message
        self.status_code = status_code


class SiteProvider(Protocol):
    """Returns the site (soil, elevation) and daily weather at a point."""

    def __call__(self, lat: float, lon: float) -> tuple[Site, pd.DataFrame]:
        """Fetch or load the site at ``(lat, lon)``."""
        ...


@dataclass
class RemoteSiteProvider:
    """Fetches NASA POWER + SoilGrids for any point; keeps recent points in memory."""

    cfg: ApiConfig
    cache_dir: Path = Path("data/raw/cache")
    max_cached: int = 32
    _cache: OrderedDict[tuple[float, float], tuple[Site, pd.DataFrame]] = field(
        default_factory=OrderedDict, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, lat: float, lon: float) -> tuple[Site, pd.DataFrame]:
        """Return the (validated) site at the snapped point, fetching it on first use."""
        key = (lat, lon)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        site_cfg = site_config_for(self.cfg, lat, lon)
        data = fetch_site_data(site_cfg, cache_dir=self.cache_dir)
        value = (Site(config=site_cfg, soil=data.soil, elevation_m=data.elevation_m), data.weather)
        with self._lock:
            self._cache[key] = value
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)
        return value


def snap(cfg: ApiConfig, lat: float, lon: float) -> tuple[float, float]:
    """Round coordinates so nearby requests share data (and the cache)."""
    return round(lat, cfg.coordinate_decimals), round(lon, cfg.coordinate_decimals)


def site_config_for(cfg: ApiConfig, lat: float, lon: float) -> SiteConfig:
    """A site configuration for any point, built from the template in ``configs/api.yaml``."""
    tag = f"{lat:+.{cfg.coordinate_decimals}f}_{lon:+.{cfg.coordinate_decimals}f}"
    name = "pt_" + tag.replace("+", "p").replace("-", "m").replace(".", "d")
    t = cfg.site_template
    return SiteConfig(
        name=name,
        placeholder=t.placeholder,
        description="requested through the API",
        lat=lat,
        lon=lon,
        weather=t.weather,
        soil=t.soil,
        management=t.management,
    )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def complete_years(weather: pd.DataFrame) -> list[int]:
    """Calendar years with a full record (a season never crosses into the next year here)."""
    counts = weather["date"].dt.year.value_counts()
    return sorted(int(y) for y in counts[counts >= DAYS_PER_YEAR_MIN].index.to_numpy())


def site_summary(cfg: ApiConfig, site: Site, weather: pd.DataFrame) -> SiteOut:
    """Soil profile and climate summary shown before optimizing."""
    years = complete_years(weather)
    w = weather[weather["date"].dt.year.isin(years)]
    per_year = w.groupby(w["date"].dt.year)[["precip_mm", "et0_mm"]].sum()
    return SiteOut(
        lat=site.config.lat,
        lon=site.config.lon,
        elevation_m=site.elevation_m,
        soil=[SoilLayerOut.model_validate(row) for row in site.soil.to_dict("records")],
        climate=ClimateOut(
            first_year=years[0],
            last_year=years[-1],
            mean_annual_precip_mm=float(per_year["precip_mm"].mean()),
            mean_annual_et0_mm=float(per_year["et0_mm"].mean()),
            mean_tmax_c=float(w["tmax_c"].mean()),
            mean_tmin_c=float(w["tmin_c"].mean()),
        ),
        surrogate_available=surrogate_applies(cfg, site.config.lat, site.config.lon),
    )


def surrogate_applies(cfg: ApiConfig, lat: float, lon: float) -> bool:
    """True when trained models exist and the point is close to the site they were trained on."""
    if not (cfg.surrogate.models_dir / "yield_water_limited_t_ha.json").exists():
        return False
    home = load_site(cfg.surrogate.site)
    return haversine_km(lat, lon, home.lat, home.lon) <= cfg.surrogate.max_distance_km


@dataclass(frozen=True)
class SolveContext:
    """Everything ``solve`` needs besides the request (loaded once per app)."""

    cfg: ApiConfig
    base: OptimizeConfig
    cultivar: CultivarConfig
    prices: PricesConfig


def load_context(cfg: ApiConfig) -> SolveContext:
    """Read the configuration files named in ``configs/api.yaml``."""
    return SolveContext(
        cfg=cfg,
        base=load_yaml_model(cfg.optimize_base, OptimizeConfig),
        cultivar=load_cultivar(cfg.cultivar),
        prices=load_prices(cfg.prices),
    )


def _prices(ctx: SolveContext, req: OptimizeRequest) -> PricesConfig:
    overrides = {k: v for k, v in req.prices.model_dump().items() if v is not None}
    return ctx.prices.model_copy(update=overrides)


def _limits(ctx: SolveContext, req: OptimizeRequest) -> FarmConstraints:
    c = ctx.base.constraints
    lim = req.limits
    return c.model_copy(
        update={
            "max_mean_irrigation_mm": lim.max_irrigation_mm or c.max_mean_irrigation_mm,
            "max_mean_cost_per_ha": lim.max_cost_per_ha or c.max_mean_cost_per_ha,
            "max_total_n_kg_ha": c.max_total_n_kg_ha
            if lim.max_n_kg_ha is None
            else lim.max_n_kg_ha,
        }
    )


def _targets(ctx: SolveContext, req: OptimizeRequest) -> YieldTargets | None:
    """Yield floors of the lowest-cost goal (request values over configured defaults)."""
    if req.objective != "min_cost":
        return None
    base = ctx.base.targets
    asked = req.targets.model_dump(exclude_none=True)
    if base is None and len(asked) < len(YieldTargets.model_fields) - 1:
        msg = "the lowest-cost goal needs min_mean_yield_t_ha and min_p10_yield_t_ha"
        raise ServiceError(msg, 422)
    if base is None:
        return YieldTargets(placeholder=False, **asked)
    return base.model_copy(update={**asked, "placeholder": base.placeholder and not asked})


def _placeholders(
    ctx: SolveContext, site: Site, req: OptimizeRequest, targets: YieldTargets | None
) -> list[str]:
    flags = []
    if targets is not None and targets.placeholder:
        flags.append("yield targets")
    if ctx.prices.placeholder and not req.prices.model_dump(exclude_none=True):
        flags.append("prices")
    if site.config.management.placeholder:
        flags.append("irrigation method")
    if ctx.base.bounds.placeholder:
        flags.append("decision bounds")
    if ctx.cultivar.placeholder:
        flags.append("cultivar parameters")
    return flags


@functools.lru_cache(maxsize=2)
def _load_surrogate(models_dir: str) -> Surrogate:
    """Load the trained models once per process (they are read-only)."""
    from potato_opt.surrogate.model import Surrogate

    return Surrogate.load(Path(models_dir))


def make_evaluator(
    ctx: SolveContext, site: Site, weather: pd.DataFrame, years: list[int], prices: PricesConfig
) -> tuple[Evaluator, str]:
    """The surrogate where it is valid (fast), otherwise AquaCrop."""
    if surrogate_applies(ctx.cfg, site.config.lat, site.config.lon):
        from potato_opt.surrogate.model import SurrogateEvaluator

        surrogate = _load_surrogate(str(ctx.cfg.surrogate.models_dir))
        evaluator = SurrogateEvaluator(surrogate, weather, ctx.cultivar, years, prices)
        return evaluator, "surrogate"
    aquacrop = AquaCropEvaluator(
        site=site, weather=weather, cultivar=ctx.cultivar, years=years, prices=prices
    )
    return aquacrop, "aquacrop"


def solve(
    ctx: SolveContext, req: OptimizeRequest, site: Site, weather: pd.DataFrame
) -> OptimizeResult:
    """Optimize a plan for the request; verify the winner with AquaCrop."""
    start = time.perf_counter()
    cfg = ctx.cfg
    all_years = complete_years(weather)
    n_years = req.years or cfg.defaults.years
    if n_years > cfg.limits.max_years:
        msg = f"years must be at most {cfg.limits.max_years}"
        raise ServiceError(msg, 422)
    if n_years > len(all_years):
        msg = f"only {len(all_years)} complete years of weather are available here"
        raise ServiceError(msg, 422)
    years = all_years[-n_years:]
    prices = _prices(ctx, req)
    limits = _limits(ctx, req)
    evaluator, kind = make_evaluator(ctx, site, weather, years, prices)
    max_evals = (
        cfg.limits.max_evals_surrogate if kind == "surrogate" else cfg.limits.max_evals_aquacrop
    )
    default_evals = (
        cfg.defaults.n_evals_surrogate if kind == "surrogate" else cfg.defaults.n_evals_aquacrop
    )
    n_evals = req.n_evals or default_evals
    if n_evals > max_evals:
        msg = f"n_evals must be at most {max_evals} for this location"
        raise ServiceError(msg, 422)

    targets = _targets(ctx, req)
    search_targets = targets
    if targets is not None and kind == "surrogate":
        k = 1 + cfg.defaults.surrogate_target_margin_pct / 100
        search_targets = targets.model_copy(
            update={
                "min_mean_yield_t_ha": targets.min_mean_yield_t_ha * k,
                "min_p10_yield_t_ha": targets.min_p10_yield_t_ha * k,
            }
        )
    problem = PlanProblem(
        evaluator, ctx.base.bounds, limits, GOAL_OBJECTIVE[req.objective], search_targets
    )
    plan, value, feasible, used = _optimize(ctx, problem, n_evals)
    best_yield = None
    if req.objective == "max_yield" and feasible:
        # Tie-break: many plans give almost the same top yield; pay for the cheapest one.
        best_yield = value
        floor = YieldTargets(
            placeholder=False,
            min_mean_yield_t_ha=value * (1 - cfg.defaults.yield_tolerance_pct / 100),
            min_p10_yield_t_ha=0.0,
        )
        cheap = PlanProblem(evaluator, ctx.base.bounds, limits, "mean_cost", floor)
        tie_evals = max(int(n_evals * TIE_BREAK_BUDGET_SHARE), 1)
        plan2, _, feasible2, used2 = _optimize(ctx, cheap, tie_evals)
        used += used2
        if feasible2:
            plan = plan2

    # Verify with the physical model, whatever the optimizer used.
    verify = AquaCropEvaluator(
        site=site, weather=weather, cultivar=ctx.cultivar, years=years, prices=prices
    )
    ev: Evaluation = verify(plan)
    seasons = [simulate(plan, site, weather, ctx.cultivar, year=y) for y in years]
    harvest_dap = round(float(np.mean([(s.date_harvest - s.date_planting).days for s in seasons])))
    planted: date = planting_date(plan.planting_doy, years[-1])
    violations = constraint_values(ev, limits)
    names = list(CONSTRAINT_NAMES)
    if targets is not None:
        violations = np.concatenate([violations, target_values(ev, targets)])
        names += TARGET_NAMES
    unmet = [UNMET_LABELS[n] for n, v in zip(names, violations, strict=True) if v > 0]
    feasible = feasible and not unmet
    return OptimizeResult(
        objective=req.objective,
        algorithm=cfg.defaults.algorithm,
        yield_targets=None
        if targets is None
        else YieldTargetsOut(
            min_mean_yield_t_ha=targets.min_mean_yield_t_ha,
            min_p10_yield_t_ha=targets.min_p10_yield_t_ha,
        ),
        best_yield_found_t_ha=best_yield,
        plan=PlanOut(
            planting_doy=plan.planting_doy,
            planting_date=planted.strftime("%m-%d"),
            plant_density_per_ha=plan.plant_density_per_ha,
            smt_pct=[float(v) for v in plan.smt_pct],
            n_doses=[NDoseOut(amount_kg_ha=d.amount_kg_ha, dap=d.dap) for d in plan.n_doses],
            n_total_kg_ha=plan.n_total_kg_ha,
            expected_harvest_dap=harvest_dap,
        ),
        evaluation=EvaluationOut(
            mean_profit=ev.mean_profit,
            p10_profit=ev.p10_profit,
            mean_yield_t_ha=ev.mean_yield,
            p10_yield_t_ha=ev.p10_yield,
            mean_irrigation_mm=ev.mean_water,
            mean_cost_per_ha=ev.mean_cost,
            years=years,
        ),
        optimizer_evaluator=kind,  # type: ignore[arg-type]
        n_evals=used,
        feasible=feasible,
        unmet=unmet,
        currency=prices.currency,
        placeholders=_placeholders(ctx, site, req, targets),
        elapsed_s=round(time.perf_counter() - start, 2),
    )


def _optimize(
    ctx: SolveContext, problem: PlanProblem, n_evals: int
) -> tuple[Plan, float, bool, int]:
    """Run the configured algorithm; return (plan, goal value, feasible, evaluations used).

    pymoo keeps the best point found (``algorithm.opt``) with feasibility first: a plan that
    meets every limit always beats one that does not; among plans that miss a limit, the one
    that misses by least wins. The goal value is returned in "higher is better" form.
    """
    d = ctx.cfg.defaults
    pop_size = min(d.pop_size, n_evals)
    if d.algorithm == "PSO":
        res, _ = run_pymoo_pso(problem, pop_size, n_evals, d.seed)
    else:
        res, _ = run_pymoo_de(problem, ctx.base.de, pop_size, n_evals, d.seed)
    best = res.algorithm.opt[0]
    feasible = bool(np.all(np.atleast_1d(best.G) <= 0))
    plan = decode(best.X, ctx.base.bounds)
    return plan, -float(best.F[0]), feasible, int(res.algorithm.evaluator.n_eval)


@dataclass
class _Job:
    job_id: uuid.UUID
    created_utc: datetime
    status: str = "queued"
    result: OptimizeResult | None = None
    error: str | None = None


class JobManager:
    """Runs optimizations in a small thread pool and remembers their results.

    Bounded everywhere: at most ``max_active`` jobs run, at most ``max_queued`` wait,
    and only the newest ``max_stored`` finished jobs are kept.
    """

    def __init__(self, max_active: int, max_queued: int, max_stored: int) -> None:
        """Create the pool and the job table."""
        self._pool = ThreadPoolExecutor(max_workers=max_active, thread_name_prefix="optimize")
        self._jobs: OrderedDict[uuid.UUID, _Job] = OrderedDict()
        self._lock = threading.Lock()
        self.max_active = max_active
        self.max_queued = max_queued
        self.max_stored = max_stored

    def _pending(self) -> int:
        return sum(j.status in {"queued", "running"} for j in self._jobs.values())

    def submit(self, work: Callable[[], OptimizeResult]) -> uuid.UUID:
        """Queue ``work``; raise ``ServiceError`` (503) when the server is full."""
        with self._lock:
            if self._pending() >= self.max_active + self.max_queued:
                msg = "the server is busy, please retry in a minute"
                raise ServiceError(msg, 503)
            job = _Job(job_id=uuid.uuid4(), created_utc=datetime.now(UTC))
            self._jobs[job.job_id] = job
            self._evict()
        self._pool.submit(self._run, job, work)
        return job.job_id

    def _evict(self) -> None:
        finished = [k for k, j in self._jobs.items() if j.status in {"done", "failed"}]
        while len(self._jobs) > self.max_stored and finished:
            self._jobs.pop(finished.pop(0))

    def _run(self, job: _Job, work: Callable[[], OptimizeResult]) -> None:
        job.status = "running"
        try:
            job.result = work()
            job.status = "done"
        except ServiceError as exc:
            job.error = exc.public_message
            job.status = "failed"
        except Exception:  # never leak internals: log them, show a reference id
            error_id = uuid.uuid4().hex[:12]
            log.exception("job %s failed (error_id=%s)", job.job_id, error_id)
            job.error = f"internal error (reference {error_id})"
            job.status = "failed"

    def get(self, job_id: uuid.UUID) -> JobOut | None:
        """Current state of a job, or ``None`` if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return JobOut(
                job_id=job.job_id,
                status=job.status,  # type: ignore[arg-type]
                created_utc=job.created_utc,
                result=job.result,
                error=job.error,
            )

    def shutdown(self) -> None:
        """Stop accepting work and wait for running jobs."""
        self._pool.shutdown(wait=True, cancel_futures=True)
