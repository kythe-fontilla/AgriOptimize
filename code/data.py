"""Step 1-4 of the data pipeline: load crop data and build per-plot coefficients.

Raw data (PSA cost and returns, PAGASA-based water needs) is read from
data/crop_parameters.csv (per hectare). A Scenario turns it into the
per-plot vectors that the model and the GA use.
"""
import csv
import math
import os
from dataclasses import dataclass, field, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "..", "data", "crop_parameters.csv")

FALLOW = 5                      # gene value for "leave the plot idle"
N_OPTIONS = 6                   # 5 crops + fallow
OPTION_NAMES = ["Corn", "Tomato", "Eggplant", "Sweet potato", "Peanut", "Fallow"]
SHORT = ["C", "T", "E", "S", "P", "-"]


def load_crops(path=CSV_PATH):
    """Read the CSV and return a dict of per-hectare numpy arrays (5 crops)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["crop_id"]))

    def col(name):
        return np.array([float(r[name]) for r in rows])

    crops = {
        "name": [r["crop"] for r in rows],
        "cost": col("cost_php_per_ha"),          # PHP/ha
        "net": col("net_php_per_ha"),            # PHP/ha, PSA published
        "price": col("price_php_per_kg"),        # PHP/kg
        "etc": col("ETc_mm_dry"),                # mm per season
        "peff_normal": col("Peff_mm_dry_normal"),
        "peff_elnino": col("Peff_mm_dry_elnino"),
        "ni_normal": col("net_irr_m3_per_ha_dry_normal"),   # m3/ha
        "ni_elnino": col("net_irr_m3_per_ha_dry_elnino"),
        "ky": col("Ky"),
    }
    # Gross revenue = cost + net, so profit matches the PSA net return exactly.
    crops["revenue"] = crops["cost"] + crops["net"]
    return crops


@dataclass
class Scenario:
    """One experimental setting. Defaults = base case."""
    name: str = "base"
    farm_ha: float = 0.82           # PSA 2022 Census of Agriculture average farm
    n_plots: int = 20               # model plots (equal size)
    budget: float = 82_000          # PHP for the season
    water: float = 1_950            # m3 irrigation supply for the season
    rain: str = "normal"            # "normal" or "elnino" (40% of normal rain)
    corn_min: float = 0.0           # optional food-security minimum share of plots
    share_cap: float = 0.40         # max share of plots for any one crop
    price_mult: float = 1.0         # price scenario (0.8 / 1.0 / 1.2)
    model: str = "L"                # "L" linear (hard water limit) or "NL" water stress
    suitability_seed: int | None = None   # None = identical plots
    penalty_mult: float = 1.0       # sensitivity of penalty scale M
    penalty_mode: str = "offset"    # "offset": F = P - M(sum V + 1[infeasible]); "static": F = P - M*sum V

    def with_(self, **kw):
        return replace(self, **kw)


@dataclass
class Instance:
    """Per-plot coefficients built from crop data + scenario (pipeline step 4)."""
    sc: Scenario
    a: float                        # plot area, ha
    cost: np.ndarray                # PHP per plot, length 6 (fallow = 0)
    revenue: np.ndarray             # PHP per plot at full water, length 6
    water: np.ndarray               # m3 per plot, length 6
    peff: np.ndarray                # mm, length 6
    etc: np.ndarray                 # mm, length 6
    ni_mm: np.ndarray               # mm, length 6
    ky: np.ndarray                  # length 6
    cap: int                        # max plots per crop
    corn_min_plots: int
    suit: np.ndarray                # (n_plots, 6) suitability, fallow column = 1
    M: float                        # penalty scale

    @property
    def profit(self):
        """Per-plot profit at full water (linear model coefficient)."""
        return self.revenue - self.cost


def suitability(n_plots, seed, low=0.7, high=1.0):
    """Synthetic plot suitability s_jk in [0.7, 1.0] (an ASSUMPTION, not data)."""
    if seed is None:
        return np.ones((n_plots, N_OPTIONS))
    rng = np.random.default_rng(seed)
    s = rng.uniform(low, high, size=(n_plots, N_OPTIONS))
    s[:, FALLOW] = 1.0
    return s


def build_instance(sc: Scenario, crops=None) -> Instance:
    crops = crops or load_crops()
    a = sc.farm_ha / sc.n_plots
    z = np.zeros(1)
    ni = crops["ni_normal"] if sc.rain == "normal" else crops["ni_elnino"]
    peff = crops["peff_normal"] if sc.rain == "normal" else crops["peff_elnino"]
    cost = np.concatenate([a * crops["cost"], z])
    revenue = np.concatenate([a * crops["revenue"] * sc.price_mult, z])
    water = np.concatenate([a * ni, z])
    etc = np.concatenate([crops["etc"], [1.0]])
    peff6 = np.concatenate([peff, [1.0]])
    ni_mm = np.concatenate([ni / 10.0, z])          # m3/ha -> mm
    ky = np.concatenate([crops["ky"], z])
    cap = int(math.floor(sc.share_cap * sc.n_plots + 1e-9))
    corn_min_plots = int(math.ceil(sc.corn_min * sc.n_plots - 1e-9))
    # M = largest profit any plan could earn (all plots on the best crop)
    M = sc.n_plots * max((revenue - cost)[:5].max(), 1.0) * sc.penalty_mult
    return Instance(sc, a, cost, revenue, water, peff6, etc, ni_mm, ky, cap,
                    corn_min_plots, suitability(sc.n_plots, sc.suitability_seed), M)
