"""Working prototype: give farm settings, get a plot-by-plot crop plan.

Examples
    python run_demo.py
    python run_demo.py --budget 150000 --rain elnino --model NL --water 1300
    python run_demo.py --corn-min 0.15 --suitability-seed 1 --model NL --rain elnino
"""
import argparse

import numpy as np

from data import OPTION_NAMES, Scenario, build_instance
from ga import GAParams, run_ga
import baselines as B


def main():
    ap = argparse.ArgumentParser(description="AgriOptimize GA crop planner")
    ap.add_argument("--farm-ha", type=float, default=0.82)
    ap.add_argument("--plots", type=int, default=20)
    ap.add_argument("--budget", type=float, default=150_000)
    ap.add_argument("--water", type=float, default=1_950, help="irrigation supply, m3/season")
    ap.add_argument("--rain", choices=["normal", "elnino"], default="normal")
    ap.add_argument("--corn-min", type=float, default=0.10, help="share of plots, e.g. 0.15")
    ap.add_argument("--price", type=float, default=1.0, help="price multiplier")
    ap.add_argument("--model", choices=["L", "NL"], default="L")
    ap.add_argument("--suitability-seed", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compare", action="store_true", help="also run baselines and exact")
    a = ap.parse_args()

    sc = Scenario(farm_ha=a.farm_ha, n_plots=a.plots, budget=a.budget, water=a.water,
                  rain=a.rain, corn_min=a.corn_min, price_mult=a.price, model=a.model,
                  suitability_seed=a.suitability_seed)
    inst = build_instance(sc)
    res = run_ga(inst, GAParams(), seed=a.seed)

    print(f"\nAgriOptimize plan: {sc.farm_ha} ha, {sc.n_plots} plots of {inst.a:.3f} ha, "
          f"budget PHP {sc.budget:,.0f}, water {sc.water:,.0f} m3, rain {sc.rain}, model {sc.model}")
    print(f"{'Plot':>4}  {'Crop':<13}{'Cost':>9}{'Water m3':>10}")
    for j, k in enumerate(res["best"]):
        print(f"{j+1:>4}  {OPTION_NAMES[k]:<13}{inst.cost[k]:>9,.0f}{inst.water[k]:>10.1f}")
    print("\nPlots per crop: " + ", ".join(f"{OPTION_NAMES[k]} {n}" for k, n in enumerate(res["counts"]) if n))
    print(f"Total cost   PHP {res['cost']:,.0f}  (budget {sc.budget:,.0f})")
    print(f"Water need   {res['water']:,.0f} m3  (supply {sc.water:,.0f}; delivered share r = {res['r']:.2f})")
    print(f"Net profit   PHP {res['profit']:,.0f}")
    print(f"Feasible     {res['feasible']}   |  {res['generations']} generations, "
          f"{res['evaluations']:,} evaluations, {res['runtime']*1000:.0f} ms")

    if a.compare:
        rows = [B.equal_split(inst), B.greedy(inst), B.random_search(inst, seed=a.seed)]
        if sc.suitability_seed is None:
            rows.append(B.milp_exact(inst) if sc.model == "L" else B.enumerate_counts(inst))
        else:
            rows.append(B.exact_assignment(inst))
        print(f"\n{'Method':<22}{'Profit':>10}{'Feasible':>10}  Plots per crop (C,T,E,S,P,fallow)")
        print(f"{'GA':<22}{res['profit']:>10,.0f}{str(res['feasible']):>10}  {res['counts']}")
        for r in rows:
            print(f"{r['method']:<22}{r['profit']:>10,.0f}{str(r['feasible']):>10}  {r['counts']}")


if __name__ == "__main__":
    main()
