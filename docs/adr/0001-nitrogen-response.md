# ADR 0001: Nitrogen effect as a yield multiplier around AquaCrop

Date: 2026-12-14 · Status: accepted (provisional parameters)

## Context
The plan includes nitrogen (N) doses and timing. AquaCrop-OSPy (the simulator we must use
as a library, unmodified) simulates water-limited yield but has no soil-fertility / nitrogen
module. DSSAT SUBSTOR-Potato models N but is an optional later step.

## Decision
`simulate()` multiplies AquaCrop's water-limited fresh yield by a Mitscherlich factor

    f(N_eff) = 1 - exp(-c * (N_soil + sum_i e(dap_i) * dose_i))

* `N_soil`: N the soil supplies without fertiliser (kg/ha),
* `c`: response rate (1/kg N),
* `e(dap)`: timing efficiency, a step function of days after planting (early doses are
  partly leached before roots can take them; late doses arrive after tuber bulking).
* Doses applied after harvest have no effect.
* The same factor scales final biomass, so the harvest index (yield / biomass) is
  independent of nitrogen.

All parameters live in `configs/cultivars/*.yaml` under `nitrogen:` with `placeholder: true`.

## Consequences
* Optimizers can trade N cost against yield, with diminishing returns (the Mitscherlich
  curve is the classic shape of fertiliser response trials).
* N does not interact with water stress inside the crop model: a known simplification.
* Replacing this with DSSAT or field-calibrated parameters changes only `sim/nitrogen.py`
  and the YAML, not the optimizer.
