# ADR 0003: Aleppo field sites, Syrian 2026 prices and where every value comes from

- Status: accepted (task 13)
- Date: 2026-12-14

## Context

The project owner supplied four files for two spring-potato sites near Aleppo:
`configs/sites/aleppo_south_tel_hadya.yaml`, `configs/sites/aleppo_west_atarib.yaml`,
`configs/prices/syria_2026_12.yaml` and `configs/benchmarks/aleppo_potato.yaml`. Each value
in them carries its own `source` text. The instruction was to read them as they are and to
use the benchmark file for comparison only. Some values the model needs are not in the files.

## Decision

1. **Files kept as written.** Each file has its own strict pydantic model
   (`potato_opt.field_data`); two small functions turn them into the existing
   `SiteConfig` and `PricesConfig`. Unknown keys are rejected.
2. **One change to a site file: the Atarib point.** The given point (36.14 N, 36.83 E) is
   inside the built-up town. The file itself says to move it to open farmland. It was moved
   to 36.127 N, 36.837 E, an irrigated field about 1.6 km south-south-east of the town,
   chosen on Esri World Imagery on 2026-12-14. Tel Hadya (36.011 N, 36.931 E) is already
   inside the station's regular field plots and was not moved.
3. **Currency.** Everything is converted to USD at the official mid rate (134.50 new SYP
   per USD, 2026-11-25), the rate the file selects in `use_for_model`. The model checks
   that the file's own USD figure for the high price (595 $/t) agrees with 80 SYP/kg at
   that rate. Seed is 58,950 SYP/t / 134.50 = 438 $/t. The file notes this price was
   set when the rate was about 110 (about 536 $/t); the instruction to use 134.50 was
   followed.
4. **Costs.** The model already prices seed, mineral N and irrigation water from the plan.
   Counting them again inside the owner's 5000 $/ha total would double-count them. Those
   three items (`seed`, `other_fertilizers`, `fuel_transport_irrigation`) make up 43.4 % of
   the published Idlib / west-Aleppo 2023 breakdown, so the fixed "other costs" are 56.6 %
   of the total: 2,830 $/ha at 5,000, and 2,264 to 4,527 $/ha over the 4,000 to 8,000 range.
   A fixed cost lowers profit but does not change which plan is best, so the cost range is
   reported as a profit shift and not re-optimized.
5. **Missing prices.** Water (0.10 $/m3), nitrogen (1.20 $/kg N) and seed-piece mass (50 g)
   keep the project's earlier placeholders. They are written in
   `configs/experiments/aleppo.yaml` with `placeholder: true` and a source line.
6. **Irrigation.** Sprinkler, as both site files say, with 75 % application efficiency.
   That is the middle of the 65 to 85 % range commonly given for sprinkler systems
   (FAO Irrigation Water Management manuals). Drip had used 90 %.
7. **Planting date.** The optimizer searches the Ministry window from 15 January to
   15 February (day 15 to day 46). The owner's 1 February (day 32) is also evaluated with
   the same plan, so the two profits can be compared.
8. **Cultivar.** The model is labelled Spunta but uses the generic potato parameters. There
   is no Spunta AquaCrop file, and the benchmark file says the choice changes results
   little. This stays a placeholder until field calibration.
9. **Benchmarks are not inputs.**
   - Yield is compared with the good-farm (35 to 50) and typical-farm (20 to 30 t/ha)
     ranges.
   - Seasonal evapotranspiration (transpiration + soil evaporation from AquaCrop) is
     compared with FAO's 350 to 650 mm crop water requirement. Irrigation is not compared
     with that range, because irrigation is ET minus effective rain plus losses.
   - The unverified 6,222 m3/ha claim is not used.

## Sources (copied from the owner's files)

| Value | Source |
|---|---|
| Tel Hadya coordinates | Ryan et al., ICARDA research station description, ageconsearch.umn.edu/record/231361 (verified: partial) |
| Atarib coordinates | Approximate town location (verified: false); moved by us, see decision 2 |
| Wells as water source | ICARDA (note in site file); sprinkler is a placeholder |
| Exchange rate 134.50 | يورونيوز عربي، 27/11/2026 |
| Potato wholesale 60–80 SYP/kg | سانا 25-26/11/2026 (sana.sy/reports/2644993) |
| Low price 300 $/t | Industrial-variety price, Idlib market 2023 (price file) |
| Seed 58,950 SYP/t | سانا (sana.sy/economy/2389980), 19/01/2026 |
| Cost breakdown 2023 | عنب بلدي، 19/07/2023 (enabbaladi.net/651173) |
| Total cost 5,000 (4,000–8,000) $/ha | Owner placeholder, Taftanaz 2023 = 4,000 $/ha (Enab Baladi English) |
| Planting window 15 Jan – 15 Feb | Ministry of Agriculture via روناهي (benchmark file) |
| National yield 25.5 t/ha | سانا 25/11/2026 and عنب بلدي 07/12/2026 |
| Good / typical farm ranges | Owner's model_check, from Idlib 2023 and north Aleppo 2018 reports |
| FAO 350–650 mm | FAO, Crop yield response to water (i2800e), potato section |

## Consequences

- Weather comes from NASA POWER, whose grid cell is about 0.5 x 0.625 degrees. Both Aleppo
  points (13 km apart) fall in the same cell and get identical daily weather. In this
  model the two sites differ only by soil from SoilGrids at 250 m:
  - Tel Hadya: about 41 % clay, 42 % silt;
  - Atarib: about 45 % clay, 21 % sand.
  A finer weather source, or a station record, is needed to see a climate difference.
- AquaCrop simulates water- and climate-limited yield without pests, disease or uneven
  management. Expect yields above the farm ranges; the gap is a yield gap that field
  calibration would close, not something the optimizer can claim to deliver.
- AquaCrop does not model frost, so the risk of the earliest planting dates is not in the
  numbers.
