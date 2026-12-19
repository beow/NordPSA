# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is NordPSA

Nordic power system model built on PyPSA. Combines LP dispatch optimization with capacity expansion (investment) for 6 aggregated zones: SE-N, SE-S, NO-N, NO-S, DK, FI. Production and consumption data are mostly from 2023–2025 and scaled in the capacity expansion step; the canonical baseline runs at 2h, and 1h/3h are available via `--resolution`.

## Setup

```bash
conda env create -f environment.yml   # create environment
conda activate nordpsa-env
pip install -e .                       # install nordpsa package
```

## Workflow

Data must be fetched and built before solving:

```bash
make data         # full pipeline: fetch (eSett, Energy Charts, NVE/ENTSO-E, ninja, Open-Meteo),
                  # synthetic SE run-of-river, then build data/processed/
make build        # only rebuild data/processed/ from data/raw/
make fetch-nve    # single steps: see Makefile (needs ENTSOE_API_TOKEN / NINJA_TOKEN)
```

### Running the model: three commands

```bash
nordpsa expand   --output run500_baseline                   # 2040 expansion, capacities optimized
nordpsa dispatch --from run500_baseline --output run501     # source's world + frozen fleet
nordpsa today    --output run502_today                      # today's system, dispatch
```

(`python -m nordpsa …` works too; the `nordpsa` command needs `pip install -e .`.)

| command | mode | world (default) | capacities |
|---|---|---|---|
| `expand` | expansion: one cyclic LP, hydro mc from the terminal curve | `2040_svk_mm` (`--world`) | optimized |
| `dispatch --from RUN` | dispatch: rolling horizon 1+3 weeks, terminal curve | inherited from RUN | frozen at RUN's `p_nom_opt` |
| `today` | dispatch | `today` | config values (today's fleet) |

**Settings are layered, later wins:** `config/defaults.yaml` ← `config/worlds/<world>.yaml` ← `--experiment FILE …` ← `--set KEY=VALUE …`. Every default lives in exactly one place (`defaults.yaml`); unknown keys are an error. The only named flags are `--output --desc --resolution --year --experiment --set --dry-run --print-config` (+ `--world`/`--from`). Everything else is a settings key:

```bash
nordpsa expand --experiment lowhydro06 --output run503_dry          # config/experiments/lowhydro06.yaml
nordpsa expand --set market.ntc_scale=0.5 --set hydro.bid_ladder=[5,34.6] --output run504
nordpsa expand --print-config                                       # show the resolved settings, run nothing
```

The fully resolved settings are saved as `results/<run>/run_config.yaml`. **`dispatch --from RUN` inherits RUN's whole world from that file** (scenarios, nuclear, VRE, NTC, dry year, heat, hydro) — nothing has to be repeated. Only the per-command sections (`period`, `solver`, `dispatch`, `expansion`) come from the current defaults + the world file, so a recalibrated terminal curve reaches a redispatch of an old expansion automatically.

- `modes:` in a world file restricts which commands may use it (`today` is dispatch-only).
- Mode-dependent values are sections, not sentinels: `expansion.spill_cost` 50 / `dispatch.spill_cost` 0.1, `dispatch.vre_curtailment_cost` 5 (never in expansion — see below), `expansion.hydro_mc_curve`, `dispatch.terminal_curve` / `terminal_anchor` / `rolling_weeks` / `lookahead_weeks`.

**Run discipline:** commit *after* a successful simulation, not before. This ensures only good runs are traced to code state. Always propose the commit message and wait for user approval before committing. Name the output directory in the commit message so results are traceable:
```bash
nordpsa expand --output run02_fleet_factors
# verify results, then:
git commit -m "Change X → ran: run02_fleet_factors"
```
Results go to `results/<output>/` and are gitignored (large files). `network.nc` contains full PyPSA network including inflow timeseries — verify correct hydrology with `n.storage_units_t.inflow`.

Visualize results:
```bash
python scripts/plot_dispatch.py results/run01_spring_flood_cyclic/ --resample 7D
```

### Tests

`pytest` runs `tests/unit/` (no data needed; also on every push via `.github/workflows/tests.yml`). Run it after any code change. It checks behaviour on toy networks and the real `config/`, not that results match earlier runs.

## Architecture

### Data flow

```
eSett API → data/raw/production_*.parquet   (actual load + generation by carrier)
            data/raw/consumption_*.parquet
EC API    → data/raw/vre_*.parquet          (VRE capacity factor profiles)
            data/raw/price_market_*.parquet (DE-LU day-ahead price)
            ↓
scripts/build_inputs.py
            ↓
data/processed/
  load.parquet            (6 zones × hourly MW)
  vre_profiles.parquet    (columns: {zone}_{carrier}, capacity factors 0-1)
  vre_pnom.yaml           (installed capacities per zone/carrier)
  nuclear_profile.parquet (availability factor per zone, 0-1)
  thermal_profile.parquet (must-run thermal MW per zone)
  market_price.parquet    (DE-LU hourly price)
            ↓
nordpsa/network/ (build_network) → pypsa.Network
            ↓
nordpsa expand | dispatch | today → results/<run>/  (+ run_config.yaml)
```

### nordpsa/ package

- `cli.py` — the three commands; `settings.py` — layered settings, `--set`, validation, `run_config.yaml`
- `run.py` — one run from resolved settings to results (the pipeline, in order)
- `world.py` — applies the world to the config: cost/demand scenarios, NTC, market cables, dry year, potentials
- `modes.py` — what differs between modes: freezing from a source run, VRE curtailment cost, hydro mc curve
- `solve.py` — cyclic LP, rolling horizon with terminal curve, result extraction/saving
- `inputs.py` — config and processed inputs, snapshots, resampling, CF boost
- `network/` — builds the PyPSA network: `build.py` (`build_network`) calls one module per component type — `core` (buses, links, load, slack), `generation` (thermal, nuclear, VRE, gas), `hydropower`, `storage`, `market`, `hydrogen`, `heat`, `ev`, `dsr`; `costs` annualizes capital costs
- `constraints/` — the `extra_functionality` callbacks: `soc` (cyclic SOC anchor), `terminal_value`, `bid_ladder`, `hydro_ops` (operation restrictions), `stability` (rotational-energy requirement, dispatch only)
- `profiles/` — time series the model is built on: `hydro_inflow` (NVE/ENTSO-E inflow + RoR, parametric spring-flood model, RoR high-frequency), `nuclear_availability` (synthetic stochastic availability), `heat_load` (When2Heat district-heating profiles)
- `data/` — clients for external sources, used only by `scripts/fetch_*.py` and `build_inputs.py`: `esett`, `ec` (Energy Charts), `entsoe` (+ Elexon), `ninja` (Renewables.ninja)
- `analysis/` — post-processing of solved runs: `energy_balance.country_balance` (per-country balance that must close to ≈ 0), used by `scripts/nordpsa_overview.py`; `stability` (rotational energy E_k and short-circuit power S_k per zone, `scripts/stability_report.py`, works on any old run)
- `wv/` — terminal curve

### Network components

| Component | Carrier | Notes |
|-----------|---------|-------|
| Bus | AC | One per zone |
| Link | — | Bidirectional NTC (p_min_pu = −1) |
| StorageUnit | hydro | Reservoir: inflow from data, SOC anchored (see below), no pumping |
| Generator | hydro | Run-of-river, must-run (p_min_pu = p_max_pu = profile) |
| Generator | nuclear | Existing fleet must-run; new build (`nuclear.add`) load-follows down to `nuclear.new_min_load` |
| Generator | wind_onshore/offshore, solar | VRE with capacity-factor profiles |
| Generator | thermal | Must-run: p_min_pu = p_max_pu = actual profile |
| Generator | gas | Dispatchable peaker, extendable |
| Generator | market | Continental price valve, p_min_pu = −1, with a price staircase (`market.elasticity`) |
| Generator | slack | Load shedding at `voll` (3000 EUR/MWh) in all six zones; `voll: null` limits it to zones without a market connection |
| StorageUnit | battery | Fixed, free (sunk): today's fleet, or the demand scenario's |
| Buses/Links/Stores | heat, H2, EV, DSR | Sector coupling from the demand scenario (`network/heat.py`, `hydrogen.py`, `ev.py`, `dsr.py`) |

### Cost model

Capital cost = `overnight_eur_per_w × 1e6 × (CRF + fom_fraction) × n_years`
CRF = `r × (1+r)^L / ((1+r)^L − 1)` with r = 0.06, fom_fraction = 0.02 unless the technology sets its own.
Capital cost is charged on `p_nom_opt` (total installed capacity, not just the increment). All extendable generators have `p_nom_min` = existing capacity and a finite `p_nom_max_mw` (20 GW nuclear/gas, 50 GW VRE per zone; without it HiGHS sees ~3e10 column bounds). Cost scenarios add interest during construction: `overnight' = OC · (1 + build_years/2 · r)`.

⚠️ **The raw objective is not a system cost.** It contains the bid-ladder offsets and the VRE curtailment cost. Real cost = `objective + objective_constant − Σ_t Σ_k (mc_t + offset_k)·d_k·w_t`. ⚠️ Demand-scenario components (batteries, electrolysers, H2 stores) are built *free* (sunk), so system cost is understated by roughly 7 % in the 2040 world.

### Zones and market connections

SE-N and NO-N have no direct continental connection; SE-S, NO-S, DK and FI have `market` generators priced at the neighbouring zone's historical day-ahead price (rescaled to 2040 levels by the demand scenario). Cable capacities are set in `zones.yaml` and overridden, in this order, by the demand scenario's `market_ntc_overrides`, then `market.ntc_scale` (all ten cables), then `market.ntc_override` (named cables). With VOLL in all zones a cable cut cannot make the model infeasible, only expensive.

Internal NTCs are **flow-based equivalents** calibrated on a flow-based-free window (locked 2026-08-22; today's world overrides snitt 2 to 5400 and NO-S↔SE-S to 500 and adds Aurora from 2025-11-14, see the bid-ladder section); the 2040 world adds `links_expansion_overrides` (Aurora SE-N–FI, NO-N↔NO-S) and the demand scenario's `ntc_overrides` (snitt 2 = 9000 MW, derated from the TSO's 10 700).

## Important design decisions

### Two passes: expansion, then dispatch

Expansion is **one cyclic LP with perfect foresight** over 2023–2025 weather; capacities are optimized. Dispatch freezes those capacities and solves a **rolling horizon** (1-week windows + 3 weeks look-ahead that is solved and discarded), with a **terminal water-value curve** at each window end. The rolling horizon exists because perfect foresight makes the endogenous water value nearly constant (1–2 unique values per zone over three years), which erases the price formation the model is meant to study.

Consequences worth knowing when reading results:
- **Per-year prices from an expansion carry a foresight rent** the dispatch cannot reproduce: the cyclic LP knows 2024 is wet and drains hard in dry 2023. Compare three-year means across modes, not single years.
- **Reservoir drift:** cyclic SOC makes expansion stock-neutral by construction. A dispatch is judged against the *measured* stock change over the window (EC: +3.13 TWh 2023-01-02 → 2025-12-31), not against zero.
- **All storage is carried between windows** (`dispatch.carry_storage`, default true since `5bccf5d`): hydro SOC as before, and now also battery SOC and every Store (EV, heat, H2) — level at the end of the kept part becomes the next window's start, with **end ≥ start** per window instead of a cyclic condition; start level `dispatch.storage_initial_frac` (0.5). ⚠️ **Dispatches up to run508 have the old behaviour:** batteries and Stores were cyclic *within each window* with a free start level, so every store jumped at each window boundary (Sunday 00:00; run508: SE-S EV −122 GWh, FI heat +201 GWh over three years). The effect on prices is small — run509 (= run508 with carry) vs run508: zone means +0.10–0.17 €/MWh, |Δ| largest Sunday evening–Monday morning, hours > 200 unchanged — but storage values μ (which often set the price, see below) were set by the cyclic condition. `--set dispatch.carry_storage=false` reproduces old runs.
- **Batteries charge and discharge simultaneously at negative prices** (run509: DK GFM battery 344 h/yr, 183 GWh of losses): burning surplus through round-trip losses is cheaper than curtailment (5 €/MWh). An LP artefact, not a window effect; check `p_store`/`p_dispatch`, not the net `p`, when auditing battery balances.
- **Who sets the price:** in run508/509 it is usually flexible sector demand (EV charging, e-fuel electrolysis) or a storage bid, i.e. a storage value μ echoing prices in other hours, rather than a generation technology. `notebooks/cells/bidstack.py:bid_curve()` (cell 10b in `notebooks/explore_results.py`; `notebooks/` is local, excluded in `.git/info/exclude`) draws real supply against a falling demand curve (fixed load at VOLL, DSR, battery charging, export tiers, sector links as bids; saturated Nordic imports as must-run) and names the partially used block at the price.

### Mode-dependent costs

| setting | expansion | dispatch | why |
|---|---|---|---|
| `spill_cost` | 50 | 0.1 | In expansion a guardrail: free spill let the optimizer overbuild VRE and dump displaced hydro (measured: −37 % NO-S wind at 50). In dispatch 50 double-counts water value, which the SOC dual already carries. Empirically inert in dispatch (spill 0 either way). |
| `vre_curtailment_cost` | 0 (forbidden) | 5 | VRE bids `vom − C`, identical to charging C per curtailed MWh when capacity is fixed — the **only** route to negative prices. With extendable VRE it becomes a production subsidy that grows with capacity, so `apply_vre_curtailment_cost` refuses to run if any VRE is extendable. C = 5 is the upper end of the guarantees-of-origin range (2–5); elcertifikat and CfDs pay nothing in negative hours. |
| hydro marginal cost | terminal curve along the normal path | VOM 0.6 + SOC dual | see next section |

### Hydro marginal cost in expansion

The reservoir's `marginal_cost` in expansion is the terminal curve evaluated along its reference path, `λ_bas · A(v)` (`expansion.hydro_mc_curve`, file `…_v13_exp73.yaml`, identical to v12_exp73). Hydro needs *some* time shape in its bid — a flat bid makes the LP degenerate — and this one comes from zone tables and measured reservoir data, not from prices.

- **λ_bas = 73 uniformly, locked.** Read directly off full-foresight reference runs: 73.02 and 72.87 EUR/MWh in all five zones and all hours, on two different grids (NO-N export capacity −39 % moved λ by 0.2 %). The dispatch file's per-zone anchors are a drift correction and must **not** be used in expansion.
- The level is nearly inert (the SOC dual absorbs it), but the curve is multiplicative, so the *shape* matters: a flat A(v) moved +5.5 GW solar and −1.0 GW offshore wind.
- `b_mean` is inert here: along the reference path the deviation term is 1 by construction.
- ⛔ **The historical-price proxy is removed.** Until 2026-08-20 the expansion bid was each zone's observed 2023–25 day-ahead price, which made the 2040 price shape circular (anchored to the prices it is meant to predict).

### Terminal water-value curve (dispatch)

`λ_k(v, z) = λ_bas[z] · A(v, z) · P_k(x − x_ref(v, z))` — v = week, x = fill, k = SOC segment (20 segments, concave). A(v) is the seasonal level, `x_ref(v)` the normal reservoir path, and B = `b_mean` sets how steeply the value responds to being off that path. Production file: `config/terminal_curves/terminal_curve_2040_gemini_v13.yaml` (= v12 with anchors × 0.976 after the per-zone bid ladder, 2026-10-03); every earlier version is in `archive/` with an index.

**Three global degrees of freedom, everything else is shape:**

| parameter | value | basis |
|---|---|---|
| `b_mean` | **4.0** uniform | First non-circular measurement of B: regression of log price on reservoir deviation with year fixed effects, EC reservoir data + ENTSO-E prices 2015–2025, gives B = 1.5–3.3; the model is flatter than reality even at 4.0 (B is sublinear in `b_mean`). Bid-curve MAE 2.94 → 2.03. |
| `a_scale` | **0.15** | Robustness: A(v) is the only seasonal signal outside `x_ref`. |
| `b_amp` | **0** | Measured near-inert in a 2×2; the measured seasonal amplitude is not distinguishable from zero. |
| `x_ref` | two harmonics, **per zone** | Least squares against EC median reservoir paths; two harmonics halve the error of one (FI R² 0.64 → 0.92). SE-S is rain-fed and needs its own path (v/s error −92 %). 52 free weekly values were tried and rejected. |
| anchors λ_bas | SE-N 64.42 · SE-S 62.95 · NO-N 68.52 · NO-S 67.93 · FI 70.76 (v13; v12 × 0.976) | A drift correction for limited foresight, not a claim that water is worth different amounts per zone; searched so the 1h dispatch ends at the measured +3.13 TWh. `today` has its own anchors (24–54, run458's × 0.93 since 2026-12-19 with the today-world grid corrections below; × 0.96 on 2026-12-18; × 1.1813 at snitt 2 = 7300 before), set in `worlds/today.yaml`. |

**Calibration targets, in order:** the observed hydro *bid curve* (production vs price) and the measured price elasticity B; seasonal ratio (winter/summer, eSett, measured on *all* hydro including RoR, per zone) and EC reservoir band are validation. ⛔ Never calibrate the curve against the price distribution — that reintroduces the circularity the proxy had.

⚠️ **Open risks:**
- **`x_ref` sensitivity is the main risk at b = 4:** a 10 pp error in the reference path costs 49 % (22 % at b = 2), and `x_ref` is measured on 2015–2025, not 2040.
- **The northern price tail overshoots** (h > 100: SE-N ~3100 vs 828 observed, NO-N ~2800 vs 320) — the known cost of b = 4.
- **FI is too sensitive** (model B 3.1–3.6 already at `b_mean` 0.8–2.0, vs measured 1.7; a zone-specific FI value is the open question), and its seasonal ratio stays short of eSett — four levers tried, none moved it.
- B is regime dependent (2015–20 ≈ 1.9, 2021–25 ≈ 4.3); choosing 4 implicitly says 2040 resembles the scarcity regime.

### Hydro bid ladder (both modes)

A single `marginal_cost` per reservoir makes the whole 52 GW fleet bid at one price, so the zone price sits *on* hydro's bid in 58–79 % of hours and hydro runs bang-bang (at its cap or floor 17–52 % of the time). `hydro.bid_ladder: [K, WIDTH]` splits dispatch into K tiers of `p_nom/K` with offsets `WIDTH·((k+½)/K − ½)`, added only to the objective, so the ladder centres on whatever the bid is in each mode.

- **Motivation is the aggregation error** — hundreds of reservoirs lumped into one per zone — mirroring the two-layer Nordic practice (seasonal water-value table → short-term bid curve). The model only has layer one.
- **Default `[3, 36]`** (offsets −12/0/+12): in a clean expansion A/B it improved all three validation observables at once (bid-curve MAE 3.67 → 3.53, seasonal-ratio error 0.83 → 0.49) for +0.41 % real cost; investment effect is a pure substitution (solar −2.7 GW, offshore wind +0.3 GW).
- ⚠️ WIDTH is not the bid span (span = WIDTH·(K−1)/K), and matching the span does not match strength: the perturbation is `SD = WIDTH·√((1 − 1/K²)/12)`. A fair K comparison holds SD fixed (`[5, 34.6]` or `[10, 34.1]` vs `[3, 36]`).
- **K = 10 at fixed SD changes almost nothing** (run503 `[10, 34.1]` vs run504 `[3, 36]`, 1h dispatch of run460, 2023–25): mean prices ±0.2, SE-S daily spread 28.4 → 28.2 €/MWh, mean hourly change unchanged; only the share of hours with a flat price (Δ < 0.1) falls 71 → 60 %. The model's too-flat intraday prices (run458 SE-S daily spread 19 vs 69 observed, `temp/ses_price_structure.py`) are therefore not caused by the number of tiers. run504 is **bit-identical** to `run460_baseline_dispatch_1h` (prices, hydro dispatch, SOC), which confirms that the new CLI reproduces the old one.
- ⛔ Calibrate WIDTH against the observed bid curve, never the price distribution.
- **Width per zone (baseline since 2026-10-03, `hydro.bid_ladder_by_zone`): SE-N 140, NO-N 110, NO-S 150, SE-S 250, FI 150** (K = 3 kept). Basis: the hydro's *within-week* response, % of reservoir capacity per 10 €/MWh above the weekly mean, in hours where hydro likely sets the price (proxy: price 5–200 and equal to another big hydro zone), measured on eSett 2023–25 (`temp/hydro_bid_slope_cond.py`): 3–5 % in SE-N/NO/FI, ~2 % in SE-S; with width 36 the model answered 11–15 % (today's world, run518) and 9–11 % (2040). Calibrated in **today's world** (run518–521: widths 36/90/150/220), where the observed price spread inside the day is used only as an **upper bound** (NO-N is capped by it at 110; its response measure wanted ~200). With the baseline (run525): response 5–6 %, SE-S 3.7 (flattens — floors/ramp, not the ladder), within-day price std SE-N 13.5 vs 13.3 observed (run518: 5.8). K = 5/10 at equal SD change little (run515–517) — the width does the work; K = 3 is marginally stiffer because its 30 €/MWh risers leave hydro idle while other flexibility sets the price.
  - ⚠️ A wider ladder **drains reservoirs** in today's world (−3.6 TWh at 150) but barely in 2040 (−0.6): anchors were re-searched on drift (`temp/anchor_search.py`) — today ×1.1813 (`worlds/today.yaml`), 2040 ×0.976 (terminal curve **v13**). Today's-world price levels then match observed in SE-S/NO-S/FI within ~1 €/MWh; SE-N/NO-N stay ~11–15 too high (pre-existing) — mostly the loose snitt 2: since 2026-12-18 today's world uses **snitt 2 = 5400 MW** (`worlds/today.yaml:grid.ntc_override`; the model's one north–south border stands for snitt 2 + snitt 3 inside SE3). Sweep with re-searched anchors (run733 7300 / run780 5800 / run787 5400 / run784 5000 / run734 unlimited): SE-S − SE-N 6.5 / 17.3 / ~22 / 27.3 / 0 €/MWh vs 20.3 observed; SE-N 42 / 34 / 31 / 26 vs 27; below ~5400 water locks up in SE-N whatever the anchor. SE-S stays ~5 too high in every tight variant. ⚠️ Today's-world runs before this date used 7300 / ×1.1813.
  - **Today's world since 2026-12-19 (run793):** also **NO-S↔SE-S = 500 MW** (was 1900: measured SE3→NO1 schedule averages only 429 MW in the 46 % of hours with NO1 − SE3 > 5 €/MWh, offered capacity ~1850 — likely snitt 3 / flow-based binding, not the border; the model ran the link full and exported 4.9 TWh/yr vs 0.3), `scenario.dk_thermal_all` (DK must-run = all measured thermal, 9.9 vs 3.2 TWh/yr; DK net import 8.9 → 2.2) and `market.in_service_dates` (Viking Link from 2023-12-29); anchors × 0.93 (drift +3.35). run787 → run793: SE-N 30.8 → 27.5 (obs 27.1), SE-S 52.7 → 47.9 (47.5), NO-S 58.5 → 59.7 (58.1), FI 47.1 → 43.9 (47.5); Σ|bias| 16.9 → 10.8, Σ MAE 101 → 97; Nordic export out 41 → 47 TWh/yr (47.7). ⚠️ FI's −3.7 is its scarcity tail (147 h/yr > 200 observed, 0–3 in every today run; run787's FI match was a coincidence), and the model's FI − SE-S is ~−4 every year vs +2/+7/−9 observed (2023/24/25). Fenno-Skan is strongly asymmetric (offered FI→SE3 283 MW vs SE3→FI 1124; model links are symmetric) and lands north of snitt 3 — flows SE-S→FI −2.8 vs +3.3 observed. **Aurora** is in today's world since run796 (`grid.link_upgrades`, `zones.yaml:link_upgrades`): SE-N–FI 1550 → 2000 MW from 2025-11-14 (the SE1→FI schedule steps 1300 → 2000 that day); 14 Nov–31 Dec 2025 FI 58.2 → 53.4 (obs 44.7), SE-N 30.3 → 33.5 (35.4), drift +3.10 TWh with unchanged anchors, but SE-N→FI still runs ~500 MW above the schedule and Fenno-Skan flows the wrong way. Compare flows against ENTSO-E *scheduled* exchanges (`data/raw/flows/sched_*`), not physical flows (SE2→SE3 phys 46.2 includes loop flow, schedule 41.5).
  - ⚠️ `dispatch --from` an OLD run (no `bid_ladder_by_zone` in its run_config) picks up the new default widths; reproduce old runs with all five widths = 36.
  - **The ladder is an investment driver, not only an operations calibration** (run532 = run541 + per-zone widths, 2023–25 @ 2h; run533 its 1h dispatch with v13): solar **−10.9 GW** (NO-S −6.6, SE-S −2.6, NO-N −1.2), offshore wind +1.1, syncons −1.2 GVA (SE-S → 0), real cost **+481 M€/yr (+2.3 %)**. A stiffer hydro shifts less water from midday to evening, so solar's market value falls. Dispatch vs run509: country prices +1.8–2.4 €/MWh, daily spread SE-N/NO-N/NO-S 21/9/17 → 30/22/30 (today observed 31/22/38), hydro response 9–11 → 5–6 % (eSett 3–5), FI hours > 200 231 → 271, reservoir +2.09 TWh (target 3.13; SE 2.50 vs 2.24). Expansion SOC dual μ rose ~2.2 (λ_bas 73 kept, v13_exp73 = v12_exp73). ⚠️ How much of today's hydro stiffness is behaviour that 2040 incentives could change is unknown — run width 36 (flexible hydro) as a sensitivity.

### Hydro operation restrictions (both modes)

`hydro_operation` in `zones.yaml`, on the reservoir after the RoR split (`constraints/hydro_ops.py`); on by default (`hydro.restrictions`). They stop the LP from shutting hydro off for weeks or running at full power week after week.

| constraint | form | value |
|---|---|---|
| `min_hourly_frac` | `p[t] ≥ f · p_nom` | **0.05** |
| `min_daily_frac` | `Σ_day p·w ≥ f · p_nom · H_day` | **0.20** |
| `max_weekly_frac_by_zone` | `Σ_week p·w ≤ f · p_nom · H_week` | SE-N 0.83 · SE-S 0.77 · NO 0.85 · FI 0.80 |
| `max_ramp_frac` (+ `_by_zone`) | `\|p[t] − p[t−1]\| ≤ f · p_nom · w_t` | **0.20** per hour (since 2026-10-02) |
| `bypass_spill` | weekly spill ≥ κ·(production − threshold) | off |

- ⚠️ **`min_hourly_frac` and `min_daily_frac` are locked against the observed bid curve** (production vs price, SE1+SE2): 0.10 → 0.05 cut the error below 10 EUR/MWh from 1.40 to 0.89 GW; relaxing the daily floor to 0.10/0.15 worsened the 20–60 EUR/MWh fit and caused hoarding. Neither comes from the literature — they are guardrails. Do not change without a new measurement.
- The weekly caps and the bypass κ come from Ek Fälth et al. (2025), Sweden only; NO and FI are assumptions argued from reservoir hours. A year-constant cap cannot capture the strong seasonality in the source.
- With cyclic SOC the constraints are consistent only if `min_daily ≤ inflow/(p_nom·H) ≤ max_weekly`; `run.py` prints that ratio per zone before solving (0.46–0.55 for 2024).
- ⚠️ Known leak: rolling windows run Sunday–Saturday while the weekly cap groups ISO weeks, so realized weeks can reach 0.848 against a 0.83 cap (1–4 weeks of 156 per zone). Expansion is exact.
- **Ramp limit 0.20 per hour** (default since run513; earlier runs had none — reproduce them with `--set hydro.operation.max_ramp_frac=0`). Basis: observed eSett hydro 2023–25 (all hydro per zone, `temp/hydro_ramp.py`): largest hourly change 17–25 % of capacity, p99 7.5–12.5 %; without a limit the model jumped p99 27–32 %, max 46–82 % (whole bid-ladder tiers). The first step of each rolling window is bounded against the previous window's solved output (safe thanks to the look-ahead). run509 / run513 (0.20) / run514 (0.10): binds in 9–15 % / 26–35 % of hours, but the daily price spread barely moves (SE-S 21.4 / 21.7 / 23.7 EUR/MWh vs 66.7 observed today; NO-S 17.3 / 17.9 / 22.1 vs 36.4), country prices +0.0–0.3 — batteries, EV, heat stores and cables take over. ⇒ hydro ramping is **not** the cause of the too-flat intraday prices; the limit is kept because it is realistic, not to move prices.
- `bypass_spill` is off because PyPSA bounds spill by the same-snapshot inflow, which can make a high-production/low-inflow week infeasible. Verified on a toy network in `tests/unit/test_hydro_ops.py`.

### Hydro SOC anchor

Both modes start from the same stock: the **measured EC level on 2023-01-02** — `hydro_soc_initial` SE-N/SE-S 0.567 · NO-N/NO-S 0.630 · FI 0.575, 76.6 of 125.4 TWh. Expansion pins SOC[0] = anchor with cyclic SOC (start = end); the rolling horizon uses it as its initial condition.

The rolling horizon has an **attractor around 77 TWh**: runs end there regardless of start, so drift is the distance to the attractor. Anchoring both modes on the measured level (which lies on it) makes them comparable; moving only dispatch to the old 3-year mean gave −7.3 TWh drift and was rejected.

### Inflow, run-of-river and other data-driven profiles

- **Inflow:** NVE/ENTSO-E measured series for SE and NO (`profiles/hydro_inflow.py`); FI uses the parametric spring-flood model, with parameters that are **hand-calibrated** in `config/hydro_params.yaml` (an old `data/processed/hydro_params.yaml` from removed fitting code may exist locally; it is never read). Verify hydrology after a run with `n.storage_units_t.inflow`: SE-N should peak ~15 GW in May and ~2.6 GW in January.
- **Run-of-river** is a must-run generator split from the reservoir, which keeps the storage volume `p_nom·max_hours`. SE's reported RoR has only ~52 distinct values per year (weekly steps; SvK reports no B11), so SE-N/SE-S/FI get synthetic high-frequency structure (`hydro.ror_hifreq`, σ 0.22), with p_nom locked and weekly energy preserved. The reservoir/RoR split barely affects the aggregate seasonal ratio: the reservoir compensates about two thirds of any change.
- **Nuclear:** existing fleet must-run on its actual availability profile; with `nuclear.add` the existing fleet switches to a synthetic stochastic profile and new reactors are extendable, load-following down to `new_min_load` (0.6 in the 2040 world). `--dry-run` prints must-run fractions per generator.
- **Thermal** is must-run on its actual profile and is not subtracted from load.

### Stability: rotational energy and grid strength (off by default; world `2040_stability`)

`stability.enabled` adds a Nordic requirement on rotational energy, `Σ_z w_z·E_k,z(t) ≥ ek_system_gws` (optional zone floors `ek_zone_floor_gws`), to a **dispatch**, and `stability.scr_min` a grid-strength floor per zone: short-circuit power of the committed synchronous machines ≥ `scr_min` × the zone's actual inverter infeed (wind, solar, battery discharge; DK exempt, `zones.yaml:stability.scr_exempt`, unless included via `stability.scr_joint`). The same per-hour constraints apply in **expansion** (hard there), where capacities are variables: synchronous condensers (`syncon.enabled`, `{zone} syncon`, p_nom = MVA, **200 €/kVA** since 2026-09-28 (was 100 up to run496), 1 % auxiliary loss as negative generation — both assumptions, see *Syncon and GFM cost references* below) and grid-forming batteries (`battery.endogenous`, `{zone} battery gfm`: inertia H·avail and fault current `sk_pu` 1.2·avail per MW regardless of operation, never counted as SCR load) contribute by capacity. World `2040_stability` = `2040_svk_mm` (kept in sync by a test) + endogenous batteries + syncons + E_k 150 GWs + SCR 2.0. Data (H, cosφ, X''_d, m_min per technology class, the `"Component:carrier"` mapping, `sync_weight`) is in `zones.yaml:stability`; settings in `defaults.yaml:stability`. `battery.keep_scenario` keeps the demand scenario's free (GFL) batteries when `battery.endogenous` adds investable ones on top (default: they are replaced). `syncon.fixed_mva` / `battery.gfm_fixed_mw` add *exogenous* syncons / GFM batteries (`{zone} syncon fixed`, `{zone} battery gfm fixed`) in any mode, e.g. to a dispatch of an older expansion; their annual cost is printed, not optimized. Fixed GFM batteries are always priced at the full battery cost — `battery.cost_scale` only discounts batteries the model builds — and, being non-extendable, their capital cost is in neither the objective nor `objective_constant` (add it by hand when comparing system costs). `scenario.battery_total` (rescale the scenario's free fleet) may be combined with `battery.endogenous` only together with `battery.keep_scenario`.

- **Commitment is linearized:** every synchronous unit that is not must-run gets `u = p_online` with `m_min·u ≤ p ≤ u ≤ p_max_pu·p_nom`, and contributes `E_k = eff·H/cosφ·u`. Must-run units (thermal, existing nuclear, RoR) contribute their `p_max_pu·p_nom`. Commitment is free; what makes inertia cost is `p ≥ m_min·u` — more online requires more *production*. **m_min therefore sets the whole price of inertia** (hydro 0.30, gas/CHP 0.40, new nuclear 0.60).
- **Soft in dispatch:** slack at `dispatch.stability_slack_penalty` (100 €/(MWs·h), ~15× the dearest real source) and `dispatch.stability_scr_slack_penalty` (10 €/(MVA·h) ≈ 15 €/MWh curtailed VRE at SCR 1.5). ⚠️ For SCR the penalty **steers the result**: the only real remedies are committing more synchronous plant and curtailing VRE, so the penalty decides how much VRE is curtailed before slack is used. Low penalty ⇒ slack measures the investment need; high ⇒ the operational-only cost. Slack used in > 1 % of hours means the requirement, not the penalty, is the problem. `stability_feasibility_report` prints E_k,max vs the requirement before solving.
- **Outputs:** `stability_online.csv`, `stability_slack.csv`, `stability_dual.csv` (€/(MWs·h), per hour) and `stability_{capacity,timeseries,summary}.csv`. ⚠️ Where the requirement is slack, `u` is not unique (anything in `[p, p/m_min]`), so `Ek_on` is only meaningful in binding hours.
- **Measuring any run** without the constraint: `lo` (u = p), `hi` (u = p/m_min) and `max` (all available online) bound the unknown commitment. SCR is measured against **actual inverter infeed**: against installed capacity it is < 1 in DK, FI and SE-S even in today's system, which works.

⚠️ **Status and limits:**
- **Everything is literature typical values, not measurements** — H, cosφ, X''_d, X_T, m_min, `sync_weight DK 0.35` (DK2's share; DK1 belongs to the continental area). The levels come from the Nordic TSOs' *Requirements for minimum inertia in the Nordic power system* (ENTSO-E, 28 Aug 2025, §1.2.1 and §2.4.1): **150 GWs** is the design kinetic energy for FCR-D *performance* — FCR-D alone keeps the frequency above 49.0 Hz after the reference incident (N-1; today **Oskarshamn 3, 1 450 MW**; Olkiluoto 3 has a system protection that sheds 300 MW load, so ≤ 1 300 MW), below it FFR is procured (~300 MW at 100 GWs post-fault); **120 GWs** is the FCR-D *stability* level (damping margin, "not critical" to go below); stability is "challenged" around **90 GWs**. The TSOs require no minimum inertia. Measured 2020–24: 0/52/0/0/0 h below 120 GWs, 88–559 h/yr below 150. A hard requirement in the model is therefore **conservative** and not calibrated against FFR cost; The TSOs' measured kinetic-energy series (real-time estimate from connected generators, published by Fingrid) was not used for calibration.
- **Inertia is a system quantity**; zone floors are a robustness (network-split) condition, not physics. HVDC gives none: the continental `market` valves contribute nothing, and DK1's AC support from Germany is not in the model.
- **Aggregation error:** one reservoir per zone makes `u` "share of the fleet online", which is reasonable for hydro but optimistic for 1.5 GW nuclear units ⇒ inertia cost is underestimated. FFR is not credited against the requirement (a fixed requirement is an upper bound on need).
- Not modelled: AC-neighbour contributions to short-circuit power, a minimum GFM share, battery state-of-charge headroom for GFM support.

**First run** (`run469_stab_ek120_dispatch_2h` vs `run468_baseline_dispatch_2h`, identical otherwise): 120 GWs is always reachable (E_k,max ≥ 212) and binds in **3.6 % of hours** (942 of 26 304), almost all May–August around midday — solar hours with low load. It is met by running reservoir hydro harder (NO-N +0.44, NO-S +0.35 GW in binding hours), never by slack or gas. Dual 2.2 €/(MWs·h) mean, 5.4 max; three-year mean prices move ≤ 0.1 €/MWh (NO-N −0.7), prices in binding hours fall (NO-N −20 €/MWh, the forced hydro production is price-taking). Reservoir end stock −0.11 TWh. ⇒ at 120 GWs the 2040 baseline has a **mild, cheap** inertia problem; the requirement level, not the mechanism, is the open question.

**SCR floor 1.5** (`run470` penalty 10, `run471` penalty 100, vs `run468`): 1.5 is the level today's world (run458) clears in ≥ 99.9 % of hours in every zone; per-zone "no weaker than today" was rejected because today's value measures each zone's surplus (NO-S has almost no wind today), not its need. The floor binds all year, not only in summer: FI ~2 150 h/yr, SE-S ~990, SE-N ~590, NO-S ~70, NO-N 0. SE-N meets it by committing hydro; **FI and SE-S by curtailing VRE** — ~1.0 TWh/yr each at penalty 100 (≈ 1.2 % of FI's, 1.5 % of SE-S's VRE), with no slack. At penalty 10 curtailment is 0.8/0.7 TWh/yr and the remainder is slack (FI 160 h/yr up to 9.4 GVA, SE-S 106 h/yr up to 16.6 GVA) — the synchronous-condenser need. Implicit grid-strength fee on VRE output: FI 2.9–3.3, SE-S 1.7–2.8, SE-N 0.35 €/MWh. Mean prices rise 0.4–0.8 €/MWh in all zones. **GFM sensitivity** (`stability.tech.ibr_<wind|solar|battery>.ibr_w` = 1 − grid-forming share; GFM infeed needs no external strength): the result hinges on it. Nordic curtailment 1.94 TWh/yr all-GFL (run471) → 0.92 with 30 % of wind GFM (run472) → 0.63 with 60 % (run473) → 0.30 with 60 % wind + 30 % solar (run474). FI is wind-driven and is solved by 30–60 % GFM wind (1.00 → 0.09 → 0 TWh); SE-S binding hours are 77 % solar, so only GFM solar helps (0.95 → 0.72 → 0.39). Batteries do not matter as load: they charge in the binding hours. ⚠️ Zone aggregate (optimistic: all machines at one node; pessimistic: no AC neighbours) — compare scenarios, don't read the levels as engineering values.

**Expansion, 2024 @ 3h** (`2040_stability`; run475 baseline with free batteries, run476/477 endogenous batteries without/with requirements, run479/478 the same at half battery cost with GFM only, `battery.cost_scale=0.5`, `battery.gfm_extra_eur_per_kw=0`):
- At the `svk_2040` battery cost (1 221 €/kW ≈ 305 €/kWh for 4 h, 156 k€/MW/yr) **no batteries are built at all**, GFL or GFM — the scenario's 12 GW of free batteries are not economic in this model (solar −4.5 GW when they go). At half cost 2.6 GW are built for arbitrage alone (DK 1.85, FI 0.71).
- The requirements cost little: +50 M€/yr at full battery cost (0.92 GVA syncon in FI, +0.5 TWh curtailment), +30 M€/yr at half cost (0.55 GVA syncon + 0.23 GW extra GFM battery in FI, +0.4 TWh). SCR binds FI ~1 500 h, SE-N ~500 h, SE-S ~400 h; E_k 150 binds 50–90 h and is met by hydro commitment.
- Per MVA of short-circuit power a syncon costs ~2 300 €/yr capital + ~1 200 €/yr auxiliary loss at 100 €/kVA; a GFM add-on to a battery built anyway ~4 800 €/yr at 40 €/kW. **GFM only wins when batteries are built for arbitrage anyway** and the add-on is cheap; the syncon cost (100 €/kVA) is itself uncertain (≈ 100–250 in projects) and flips the choice at ~150–200.
**Full scale** (2023–2025 @ 3h, half battery cost, GFM only; run480 with E_k 150 + SCR 2.0 vs run481 without; 1h dispatches run482 vs run483):
- **Built for stability:** synchronous condensers **3.0 GVA in FI** and **0.56 GVA in SE-S**, GFM batteries +0.27 GW in FI (1.0 GW total; DK 3.0 GW is arbitrage). Solar moves out of SE-S (−5.5 GW; +0.9 FI, +0.9 SE-N), offshore wind +0.8 GW in NO-S. Curtailment +0.6 TWh/yr. Objective +0.14 G€/yr (+0.45 %; the objective contains non-cost terms, so read it as indicative). In expansion E_k binds 535 h/yr, SCR FI 1 140, SE-N 870, SE-S 730, NO-S 180 h/yr.
- **1h dispatch** (frozen fleet, soft): E_k never needs slack; SCR slack in SE-S 84 h/yr (up to 13.8 GVA) and FI 15 h/yr (3.8 GVA) — below the 1 % alarm, but the 3h expansion under-sizes SE-S's midday solar peaks. Mean prices SE-N/SE-S +1.8–1.9 €/MWh, FI +0.7, NO-S −0.6; VRE output −1.6 TWh/yr; reservoir end stock −0.2 TWh.
- Runtime on the current machine: 14.9 h (with requirements) and 8.0 h (without) for the expansions, ~1 h per 1h dispatch.
- Solve time: the new extendable components, not the stability constraints, dominate — 25 min baseline, 89 min with GFL+GFM batteries and syncons, 152 min with requirements; GFM only: 81 min.

**Joint SCR requirement SE-S + DK2** (`stability.scr_joint`, off by default; tested with `{SE-S: {DK: 0.35}}`): a share of an exempt zone's short-circuit power *and* inverter infeed is added to a host zone's floor, `S_k,SE-S + 0.35·S_k,DK ≥ scr_min·(P_IBR,SE-S + 0.35·P_IBR,DK)`. DK2 (≈ 0.35 of DK) is AC-connected to SE4; a constant stiffness credit to DK2 would count SE4's machines twice. Only exempt zones may be added and a zone's shares sum to ≤ 1 (`constraints/stability.py:scr_joint`); the constraint keeps the name `scr-SE-S`. DK's own SCR on its own machines is median 0.9 (CHP only, ≤ 7 GVA vs 32 GW solar), which is why DK stays exempt on its own.
- **Frozen fleet** (`run485` vs `run484`, senuc15exo 1h dispatch, E_k 120, SCR 2.0, penalty 100): Nordic curtailment 9.5 → 16.1 TWh/yr (SE-S 1.9 → 5.7, DK 1.6 → 4.6), all of the increase at midday Apr–Sep, solar-driven (≈ 4 TWh solar, 2.6 wind — they bid the same, so the split is arbitrary); SE-S floor binds 1 067 → 1 664 h/yr; prices +1.5–2.5 €/MWh; continental export −4.2 TWh. ⚠️ DK curtailment is overstated: 1 MW curtailed anywhere in DK relieves only 0.35 MW, so ~2/3 of it corresponds to DK1 plants that would not help DK2.
- **Expansion** (2024 and 2025 @ 3h, one year each, run486/487 and run488/489 with/without): +2.3 / +3.3 GVA synchronous condensers in SE-S (none in DK — they would count only 0.35), SE-S solar −1.8 GW in 2024, curtailment only +0.4 / +0.6 TWh, objective +44–46 M€/yr (+0.17 %). With investment DK2's load is cheap; run485's curtailment is a frozen-fleet effect. One-year runs take ~2.3 h each vs 15 h for three years.
- ⚠️ SE-S is SE3+SE4: Ringhals/Forsmark/Oskarshamn count as fully available to Skåne and DK2, so the "one point" optimism is large exactly here.

**SCR floor level — cost curve** (expansion 2025 @ 3h, same setup as run488 incl. `scr_joint`, only `scr_min` varied; run492 none / run490 1.5 / run488 2.0 / run491 3.0): synchronous condensers 0 / 2.6 / 7.7 / 18.1 GVA (SE-S 0.9 / 3.7 / 8.5, FI 1.7 / 4.0 / 8.5, SE-N 1.05 at 3.0); SE-S solar 20.7 → 17.3 → 16.6 → 15.3 GW (moves to FI/NO-S); curtailment 3.3 / 4.1 / 5.1 / 7.0 TWh; objective +59 / +141 / +341 M€/yr (+0.23 / 0.56 / 1.35 %); Nordic mean price +0.4 / +0.8 / +1.5 €/MWh. Cost rises faster than the level. **Grid strength buys inertia:** E_k 150 binds 990 h/yr without an SCR floor but only 93 h at 3.0. Each run ~2 h; the E_k row itself costs nothing — the commitment variables, needed by SCR too, triple solve time vs no requirements.
- **What the levels mean:** real SCR is at a point of connection per plant (rules of thumb: > 3 strong, 2–3 weak, < 2 very weak; GFL wind tunable to ~1.5, GFM ~1). The zonal measure lumps all machines and infeed into one point with no network impedance, so it is an **upper bound** on any node's fault level (a 200 km 400 kV line passes at most ~2.7 GVA) — zonal 2 ≠ SCR 2 at a wind farm. Calibrate against today's system instead: run458 (hi commitment) is below 2 only in SE-N (0.8 % of hours) and below 3 in SE-N 3.1 % / FI 0.7 %; 2040 without a floor (run461) has FI median 2.6 (vs 13 today), 36 % of hours < 2. ⇒ **2.0 ≈ "no weaker than today's weakest hours"** (main level); 1.5 is weaker than anything experienced; 3.0 is stricter than today.

**Blog base with requirements** (run461's world, `2040_svk_mm` + `senuc15exo`, with E_k 120 + SCR 2.0 hard + `scr_joint` SE-S/DK 0.35 + syncons; the scenario's 12 GW free GFL batteries kept; run493 expansion 2023–2025 @ 2h, 18.8 h; run494 its 1h dispatch, penalties 100/100, 1.2 h):
- **vs run461:** syncons 6.5 GVA (SE-S 3.15, FI 3.3); SE-S solar −5.6 GW (FI +1.1, SE-N +0.9 up to its 1.28 GW cap), NO-S offshore wind +0.65 GW; real cost +198 M€/yr (+0.97 %). Dispatch: curtailment 2.2 → 3.9 TWh/yr, continental export −1.3, syncon auxiliary load 0.6 TWh/yr; no slack; hours with E_k < 120 GWs 278–1 149 (hi–lo) → 0; price tails unchanged (the requirements bind on sunny low-price days, not in scarcity hours).
- **Country prices, LMA weighting** (run494 / run461 dispatch / LMA26 MM): SE 67.1 / 65.3 / 67.6, NO 70.7 / 70.5 / 70.8, DK 77.3 / 76.9 / 73.0, FI 76.5 / 75.4 / 67.8. FI's gap is the tail: 7.0 of its 8.7 €/MWh come from hours > 200 (imports into FI at their limit 35–48 % of hours). DK's is the level: its median equals the modelled German import price (80.6), and (hypothesis, untested) the model's single DK zone lacks DK2's pull towards SE prices.
- ⚠️ **run191 (the June 2026 blog base) is not comparable:** its hydro bid was the historical 2023–25 price (proxy, removed 2026-08-20; NO price correlation 0.97 with the bid), its 1.5 GW nuclear was free (capex artefact, +846 M€/yr), FI had no H2 store so electrolysers released only at 1 980 €/MWh, and FI/DK heat carried 35 €/MWh electricity tax (zeroed 2026-08-16).

**Syncons vs GFM batteries** (run495 vs run496: the blog base as in run493, but 2025 @ 3h, `battery.keep_scenario=true` + GFM batteries at half cost, with/without requirements; 68 min in parallel): the requirements build **no** GFM batteries — 1.45 GW in DK in both runs, built for arbitrage. They are met by 7.4 GVA syncons (SE-S 3.3, FI 4.0) at +206 M€/yr (+1.00 %), the same picture as run493 ⇒ leaving GFM batteries out of run493 did not change its result. Per MVA of fault current a battery built only for grid strength costs ~65 k€/yr (78 k€/MW/yr ÷ `sk_pu` 1.2) vs ~15 k€ for a syncon (8.6 k capital at the assumed 100 €/kVA + ~6 k for the assumed 1 % auxiliary loss, `zones.yaml:stability.tech.syncon.aux_loss_pu`, at run494's prices), ~4×; GFM only pays as an add-on to batteries built anyway. Not tested: syncon cost at 250 €/kVA.

**Syncon and GFM cost references** (researched 2026-09-28; details in the memory files `reference_syncon_costs`, `reference_gfm_battery_costs`): neither the DEA *Technology Data for Energy Transport* (2025, compensation: STATCOM 119–202 kEUR/MVAr, SVC 46–78; no syncons, no O&M or losses) nor NREL/NLR ATB 2025 (generation and storage only) has a syncon cost. Project data: ElectraNet (South Australia, 4 units with flywheels, 2019–21) AER-approved 166 MA$ for ~508 MVA ≈ **200 €/kVA** incl. connection (the MVA figure is from a search excerpt, not verified); Transgrid (NSW, 10 units, 2026) +38 % against plan. National Grid Stability Pathfinder 2 cleared at ~4 000 per MVA of short-circuit level per year, about the model's annual syncon cost per MVA_sc. ⇒ 200 €/kVA. GFM: the add-on to a new battery is "negligible" to 3–8 % of capex (NEM, 2025–26), inverter fault current 1–2 pu against 5–6 for synchronous machines; Transgrid plans 900 MW of GFM batteries in place of 2 syncon sites, but AEMO does not yet accept GFM for the minimum (protection-quality) fault level.

**Half of the scenario batteries grid-forming** (2025 @ 3h, `scenario.battery_total=[6, 2]` + `battery.gfm_fixed_mw` {SE-N 500, SE-S 2 250, DK 1 900, FI 1 350}, syncon 200 €/kVA, investable GFM at svk_2040 cost; run499/500 without and run501/502 with `senuc15exo`, each pair with/without requirements, `temp/gfmhalf_compare.py`): the requirements cost **+273 M€/yr** without the exogenous nuclear and **+237** with it ⇒ the 1.5 GW of nuclear saves **36 M€/yr** of stability cost (≈ 1.5 GVA fewer syncons in SE-S), against its 846 M€/yr capex — stability is not cheap *because of* the nuclear. Syncons 5.0 GVA (SE-S 2.0, FI 3.0) resp. 3.4 GVA (SE-S 0.46, FI 3.0); SE-S solar −7.4 GW in both. No investable batteries and no endogenous nuclear are built. run505/506 repeat run501/502 with new GFM batteries at **half** cost: **still none built** and the results are identical — the 12 GW exogenous fleet saturates arbitrage, and per MVA of fault current a syncon stays cheaper.

**Stability baseline** (run507 expansion 2023–25 @ 2h, 18.0 h; run508 1h dispatch, penalties 100/100; `temp/run_507_508.sh`, `temp/stab_baseline_compare.py`): run461's world + E_k 120 + SCR 2.0 hard + `scr_joint` SE-S/DK 0.35 + syncons at 200 €/kVA; the scenario's 12 GW split into 6 GW free GFL (`scenario.battery_total=[6, 2]`) and 6 GW fixed GFM; no investable batteries. Reference run461. System cost with all 12 GW charged at svk_2040 (1 188 M€/yr, added to every run): run461 21 550, run493 21 748, **run507 21 774 M€/yr ⇒ requirements +224 M€/yr (+1.04 %)**; doubling the syncon price is almost exactly offset by the GFM half of the fleet (+26 against run493). Syncons **2.98 GVA** (SE-S 0.66, FI 2.32; run493 6.46); SE-S solar 22.0 → 13.6 GW (FI +1.6, SE-N +0.9 to its cap), NO-S offshore wind +0.8. Dispatch run508: country prices SE 67.8 / NO 70.7 / DK 77.4 / FI 76.3 (LMA26 MM 67.6 / 70.8 / 73.0 / 67.8; run461 SE 65.3); curtailment 2.2 → 4.5 TWh/yr; Swedish net export 17.5 → 10.7 TWh (LMA26 5); E_k ≥ 120 every hour, SCR p05 FI 2.00 / SE-S 2.91, no slack; price tails unchanged.
- ⚠️ **Investable batteries can stall the 2h/3-year expansion:** the first run507 (with new GFM batteries at half cost) had IPX build its starting basis at iteration 3 instead of ~12–14, which took 1 h, and the next iterations took > 40 min each; it was stopped. Without investable batteries the start matched run493. A fast one-year 3h test (run505, 75 min) did not predict this.

**Inertia vs Svk LMA26** (docs/lma2026.pdf §5.8, pp. 98–103): Svk counts hours < 120 GWs in *normal operation* (no contingency subtracted); LMA26 does not say what 120 is based on — per the TSOs it is the FCR-D stability level, while the N-1-linked level is 150 (see Status and limits). run461 corresponds to Svk's MM 2040 (1.5 GW new nuclear); Svk reports 7 h/yr, run484's requirement binds ~9 h/yr. Without a requirement our count is a range, because commitment is undetermined: run461 1 148 (u = p) to 278 h/yr (u = p/m_min). The median matches Svk's (~205–210 GWs); our summer-night bottom is deeper (87 GWs at best vs ~110–115).

### Solver

HiGHS IPM **with crossover** (`run_crossover: "on"`) is required for expansion: without it `p_nom_opt` stays near `p_nom_min` even where investment pays (interior primal, not a vertex).

## Config

- `config/zones.yaml` — the model's DATA: zones with hydro/nuclear capacity, NTC links (+ `links_expansion_overrides`), market connections, technology costs, `cost_scenarios`/`demand_scenarios` definitions, `hydro_operation` parameters, solver settings, simulation period.
- `config/defaults.yaml` — run SETTINGS and their defaults (which parts of the data are used, and how).
- `config/worlds/*.yaml` — `2040_svk_mm` (default for `expand`), `today` (default for `today`, dispatch only).
- `config/experiments/*.yaml` — named deviations, e.g. the seven standard scenarios run by `scripts/run_batch.py`.
- `config/terminal_curves/` — the two active terminal curves (v13 for dispatch, v13_exp73 for expansion); `archive/` holds every earlier version and sweep variant, indexed in `archive/README.md`.
