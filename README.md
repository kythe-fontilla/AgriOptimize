# AgriOptimize

**Genetic algorithm–based crop assignment for diversified smallholder farms under budget, water, and food-security constraints**

AgriOptimize is a genetic algorithm (GA) that decides which of five crops (white corn, tomato, eggplant, sweet potato, peanut), or fallow, to plant on each of 20 plots of a representative 0.82 ha farm in Northern Mindanao, Philippines. It maximizes net profit while respecting a production budget, a dry-season irrigation supply, an optional corn minimum for household food security, and a per-crop share cap for diversification. A nonlinear water-stress model (FAO-66 yield response) and synthetic plot-suitability scores can be switched on. Crop economics come from the Philippine Statistics Authority (PSA); water needs come from PAGASA 1991–2020 climate normals for Malaybalay, Bukidnon, processed with the FAO-56 method. The GA is benchmarked against exact optima (MILP, enumeration, assignment solver), random search, a greedy rule, and a farmer-style equal split, under normal and El Niño conditions.

This repository holds the code, input data, and results behind the paper:

> K. F. Fontilla, "AgriOptimize: Genetic Algorithm-Based Crop Assignment for Diversified Smallholder Farms Under Budget, Water, and Food-Security Constraints," 2026. ([Paper Link](https://www.overleaf.com/project/6b1e4004cb58a65334b01802/share#c222412a2ab7caa999f3dab510752dff1a4f4dc805b25a92))

## Installation

Python 3.10 or newer.

```bash
git clone <repo URL>
cd <repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`scipy` must be 1.9 or newer, because the MILP baseline uses `scipy.optimize.milp`. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11.

## Quick start: the prototype

Run every command from inside `code/`; the scripts read `../data/` and write `../results/` relative to it.

```bash
cd code
python run_demo.py                       # base case: 0.82 ha, 20 plots, PHP 82,000, 1,950 m3, normal rain
python run_demo.py --compare             # also show equal split, greedy, random search, exact optimum
python run_demo.py --model NL --rain elnino --water 1300 --suitability-seed 1 --compare
python run_demo.py --corn-min 0.15 --budget 150000
python run_demo.py --help                # all options (--farm-ha, --plots, --price, --seed, ...)
```

The base case returns 8 eggplant, 8 sweet potato and 4 peanut plots: cost PHP 81,498, water 872 m3, profit PHP 104,859.

## Reproducing the paper

| Paper item | Command (from `code/`) | Where to read it |
|---|---|---|
| Table I (crop parameters) | `python ../data/etc_malaybalay.py` (water columns) | `data/crop_parameters.csv` |
| Table III (GA vs. exact optimum) | `python experiments.py` | `results/summary.csv`: `exact_profit`, `ga_best`, `ga_mean`, `ga_sd`, `ga_mean_gap_pct`, `ga_hit_rate`, `ga_feasible_rate` |
| Table IV (profit by method, El Niño + water stress) | `python experiments.py` | `results/summary.csv`, rows `NL El Nino W*` and `NL+suit* *`: `exact_profit`, `ga_mean`, `rs_mean`, `greedy_profit`, `equal_profit` (suitability rows: mean of the 3 layouts) |
| Table V (effect of each constraint) | `python experiments.py` | `results/summary.csv`, rows `L *`: `exact_profit`, `exact_counts` |
| Penalty design (Sec. III-D) | `python experiments.py --only Penalty` | rows `Penalty static/offset x0.1/x1.0/x10.0`; per-run plans in `results/runs.csv` |
| Fig. 2 (convergence) | `python fig2_convergence.py` | `results/fig2_convergence.pdf/png` |

Note: `data/eto_malaybalay.py` prints its table and then tries to save `/tmp/ag/mlb.json`, so it ends with an error unless that folder exists; the printed values are still correct. `data/etc_malaybalay.py` has the ETo values hard-coded and runs on its own.

`python experiments.py` runs the full grid of **35 scenarios x 30 seeds** in about 25 s on a laptop-class CPU and overwrites `results/summary.csv`, `results/runs.csv` and `results/convergence.png/pdf`. The 35 scenarios are the 29 reported in the paper's main results (870 GA runs) plus the 6 penalty-design scenarios. GA and random-search seeds are fixed, so a rerun reproduces every non-runtime column exactly. For a quick check: `python experiments.py --runs 5 --only NL`.

Two numbers in the paper are not part of the experiment grid. Reproduce them with:

```bash
cd code
python -c "
from data import Scenario, build_instance
import baselines as B
from ga import run_ga
# brute force over all 6^10 = 60.5 million plans vs. the assignment solver (about 35 s)
i = build_instance(Scenario(model='NL', rain='elnino', n_plots=10, suitability_seed=1))
print(B.exact_assignment(i)['profit'], B.brute_force(i)['profit'])
# N = 40, water stress + suitability: exact solver runtime and GA gap (about 30 s)
i = build_instance(Scenario(model='NL', rain='elnino', water=1300, n_plots=40, suitability_seed=1))
ex = B.exact_assignment(i); opt = ex['profit']
gaps = [(opt - run_ga(i, seed=s)['profit']) / opt * 100 for s in range(30)]
print(ex['runtime'], sum(gaps) / 30, min(gaps))
"
```

## Method summary

**Chromosome.** One gene per plot, value 0–5 (0 corn, 1 tomato, 2 eggplant, 3 sweet potato, 4 peanut, 5 fallow).

**GA settings** (`ga.GAParams`). Population 100, random initialization, tournament selection (k = 3), one-point crossover (p = 0.8), random-reset mutation (p = 0.05 per gene), elitism 2, stop at 300 generations or 50 generations without improvement.

**Fitness.**
`F = Profit − M·(V_B + V_W + V_F + V_S + δ)`, where V are the relative violations of budget, water, corn minimum and share cap; δ = 1 if any constraint is violated, else 0; M = N·a·(best net return per ha) ≈ PHP 173,200.

Why δ is there: without it (`penalty_mode="static"`), the GA returned an infeasible plan in 30 of 30 runs for the linear El Niño case at 1,950 m3, because exceeding the water supply by 16.6 m3 earned more than the penalty cost. With δ (`penalty_mode="offset"`, the default), every infeasible plan scores below every feasible one, and V still ranks infeasible plans by how close they are to feasible.

**Water-stress model (`--model NL`).** Water is no longer a hard limit. Every plot receives the same share r = min(1, W/D) of its net irrigation need D, actual ET is Peff + r·NI, and yield follows the FAO-66 relation with crop Ky.

**Exact baselines.** MILP for the linear model; enumeration of all 53,130 crop-count vectors for water stress with identical plots; for suitability, fix the counts and solve an assignment problem per count vector (checked against brute force at N = 10).

## Base-case settings

- 0.82 ha, N = 20 plots of 0.041 ha; dry season, planting on 1 January.
- Budget PHP 82,000 (about PHP 100,000/ha); share cap 40% (8 plots per crop); corn minimum 0% (scenarios at 15% and 30%).
- Water supply per season: 2,600 m3 (100%), 1,950 m3 (75%, base), 1,300 m3 (50%), set from the El Niño equal-split need (about 2,600 m3). The normal-season equal-split need is only about 850 m3, so water binds only under El Niño.
- El Niño = 40% of normal rainfall.
- Net return per ha = PSA published value; revenue = cost + net, so profits match Table I.
- Ky: maize 1.25, tomato 1.05, groundnut 0.70 (FAO-66); eggplant 1.1 (pepper proxy), sweet potato 1.1 (potato proxy).
- Suitability s_jk ∈ [0.7, 1.0] is synthetic (seeds 1, 2, 3). It is an assumption, not measured data.

## Data sources

| Data | Source |
|---|---|
| Cost, yield, farm-gate price, net return (tomato, eggplant, sweet potato, peanut) | Philippine Statistics Authority, *Production Costs and Returns of Selected Agricultural Commodities 2019–2021*, 2022 (2021 values) |
| Same for white corn | Philippine Statistics Authority, *Production Costs and Returns of Palay and Corn 2017–2019*, 2020 (2019 values; latest official corn data). Yield derived as gross return ÷ price |
| Monthly rainfall, temperature, humidity | PAGASA, *Climatological Normals (1991–2020): Malaybalay, Bukidnon* (8°09′N, 125°08′E, 689.5 m) |
| Reference ET and crop ET method | R. G. Allen, L. S. Pereira, D. Raes, M. Smith, *Crop Evapotranspiration*, FAO Irrigation and Drainage Paper 56, 1998; L. S. Pereira et al., FAO-56 Kc updates for field crops and vegetables, *Agric. Water Manage.* 243, 2021 |
| Yield response factors (Ky) | P. Steduto, T. C. Hsiao, E. Fereres, D. Raes, *Crop Yield Response to Water*, FAO Irrigation and Drainage Paper 66, 2012 |
| El Niño rainfall assumption | PAGASA climate advisories ("way below normal" rainfall class) |
| Farm size | PSA, 2022 Census of Agriculture and Fisheries |

Notes on the water calculation (`data/eto_malaybalay.py`): solar radiation is estimated from the temperature range (FAO-56 Hargreaves radiation formula, k = 0.16 for an interior site) and wind speed is set to 1 m/s at 10 m, because the normals do not provide them. Effective rainfall uses the dependable-rain formula Peff = 0.8P − 25 (P > 75 mm), else max(0.6P − 10, 0).

## Limitations

- With identical plots the problem has only 53,130 count vectors, and exact methods solve it in under 0.1 s. There, the GA's role is validation.
- With water stress and suitability, an exact method still exists here (fix counts, then solve an assignment problem) because every plot gets the same delivered share r. It took about 0.4 s at N = 20 and about 28 s at N = 40 (476,902 count vectors), against 7–26 ms per GA run at N = 20 (about 40 ms at N = 40). The GA does not depend on this structure, so it would still apply if water were delivered differently per plot.
- GA quality drops as N grows with the same 300-generation limit: mean gap 0.62–0.96% at N = 20 with suitability, 2.8% at N = 40 (best run 0.85%); linear model 0.47% at N = 40.
- Under a tight PHP 50,000 budget the GA stops 2.2% below the optimum in every run (a local optimum that needs 3–4 plots changed at once).
- Suitability scores are synthetic, corn data are from 2019, and only one season and one weather station are modeled.

