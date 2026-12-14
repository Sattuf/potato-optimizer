"""The plan optimization problem in pymoo form: variables, objective, constraints.

Decision vector ``x`` (all continuous for the optimizer; integers are rounded):

    [planting_doy, plant_density_per_ha, smt1..smt4, n_amount_1..k, n_dap_1..k]
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymoo.core.problem import ElementwiseProblem

from potato_opt.config import FarmConstraints, PlanBounds, YieldTargets
from potato_opt.optimize.evaluate import Evaluation, Evaluator
from potato_opt.sim.aquacrop_sim import SimulationError
from potato_opt.sim.models import NDose, Plan

N_SMT = 4
# Returned when a plan cannot be simulated: worse than any real plan, and infeasible.
FAILED_OBJECTIVE = 1e12
FAILED_CONSTRAINT = 1e12
CONSTRAINT_NAMES = ("water", "cost", "nitrogen")
TARGET_NAMES = ("mean_yield", "p10_yield")  # extra constraints when yield targets are given
# Objectives the optimizer can pursue, as "quantity to maximize". Cost is minimized, so its
# value is negated; every other objective is an ``Evaluation`` attribute maximized as is.
MINIMIZED = frozenset({"mean_cost"})


def variable_bounds(bounds: PlanBounds) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bound vectors ``(xl, xu)`` in decision-vector order."""
    lows = [bounds.planting_doy.low, bounds.plant_density_per_ha.low]
    highs = [bounds.planting_doy.high, bounds.plant_density_per_ha.high]
    lows += [r.low for r in bounds.smt_ranges()]
    highs += [r.high for r in bounds.smt_ranges()]
    lows += [bounds.n_dose_kg_ha.low] * bounds.n_splits + [bounds.n_dose_dap.low] * bounds.n_splits
    highs += [bounds.n_dose_kg_ha.high] * bounds.n_splits + [
        bounds.n_dose_dap.high
    ] * bounds.n_splits
    return np.array(lows, dtype=float), np.array(highs, dtype=float)


def decode(x: np.ndarray, bounds: PlanBounds) -> Plan:
    """Decision vector -> ``Plan`` (days rounded; zero-amount doses dropped)."""
    k = bounds.n_splits
    amounts = x[2 + N_SMT : 2 + N_SMT + k]
    daps = x[2 + N_SMT + k : 2 + N_SMT + 2 * k]
    doses = sorted(
        (
            NDose(amount_kg_ha=round(float(a), 1), dap=round(float(d)))
            for a, d in zip(amounts, daps, strict=True)
        ),
        key=lambda d: d.dap,
    )
    smt = [float(v) for v in x[2 : 2 + N_SMT]]
    return Plan(
        planting_doy=round(float(x[0])),
        plant_density_per_ha=round(float(x[1])),
        smt_pct=(smt[0], smt[1], smt[2], smt[3]),
        n_doses=tuple(d for d in doses if d.amount_kg_ha > 0),
    )


def constraint_values(ev: Evaluation, limits: FarmConstraints) -> np.ndarray:
    """``g(x) <= 0`` form: water quota, budget, nitrogen cap."""
    return np.array(
        [
            ev.mean_water - limits.max_mean_irrigation_mm,
            ev.mean_cost - limits.max_mean_cost_per_ha,
            ev.n_kg_ha - limits.max_total_n_kg_ha,
        ]
    )


def target_values(ev: Evaluation, targets: YieldTargets) -> np.ndarray:
    """``g(x) <= 0`` form of the yield floors: mean yield and bad-year (P10) yield."""
    return np.array(
        [targets.min_mean_yield_t_ha - ev.mean_yield, targets.min_p10_yield_t_ha - ev.p10_yield]
    )


def objective_value(ev: Evaluation, objective: str) -> float:
    """The quantity to maximize (pymoo minimizes, so callers negate it).

    ``mean_profit``, ``p10_profit`` and ``mean_yield`` are maximized; ``mean_cost`` is
    minimized, which is the same as maximizing ``-mean_cost``.
    """
    value = float(getattr(ev, objective))
    return -value if objective in MINIMIZED else value


class PlanProblem(ElementwiseProblem):  # type: ignore[misc]
    """Optimize one goal (profit, yield or cost) subject to the farmer's limits.

    With ``targets`` two more constraints are added: the mean and bad-year yield must reach
    the given floors (the "lowest cost of a successful season" goal).
    """

    def __init__(
        self,
        evaluator: Evaluator,
        bounds: PlanBounds,
        limits: FarmConstraints,
        objective: str,
        targets: YieldTargets | None = None,
        **kwargs: Any,
    ) -> None:
        """Set up variables, one objective and three (or five) inequality constraints."""
        xl, xu = variable_bounds(bounds)
        n_constr = len(CONSTRAINT_NAMES) + (len(TARGET_NAMES) if targets else 0)
        super().__init__(n_var=len(xl), n_obj=1, n_ieq_constr=n_constr, xl=xl, xu=xu, **kwargs)
        self.evaluator = evaluator
        self.plan_bounds = bounds
        self.limits = limits
        self.objective = objective
        self.targets = targets

    def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        try:
            ev = self.evaluator(decode(x, self.plan_bounds))
        except SimulationError:
            out["F"] = [FAILED_OBJECTIVE]
            out["G"] = [FAILED_CONSTRAINT] * self.n_ieq_constr
            return
        out["F"] = [-objective_value(ev, self.objective)]
        g = constraint_values(ev, self.limits)
        if self.targets is not None:
            g = np.concatenate([g, target_values(ev, self.targets)])
        out["G"] = g
