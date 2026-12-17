"""Step 14: run every scenario 30 times and write the statistics.

Outputs (in ../results/):
    runs.csv          one row per GA / random-search run
    summary.csv       one row per scenario: baselines, exact optimum, GA and RS statistics
    convergence_*.png best-so-far fitness per generation (mean of 30 runs)

    python experiments.py            # full grid, 30 runs
    python experiments.py --runs 5   # quick check
"""
import argparse
import csv
import os
import time

import numpy as np

import baselines as B
from data import Scenario, build_instance
from ga import GAParams, run_ga

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")

BASE = Scenario()      # 0.82 ha, N=20, PHP 82k, 1,950 m3, normal rain, corn 0%, price 1.0, L


def scaled(sc, farm_ha):
    """Change farm size and scale budget and water with area (same per-ha levels)."""
    f = farm_ha / BASE.farm_ha
    return sc.with_(farm_ha=farm_ha, budget=round(BASE.budget * f), water=round(BASE.water * f))


def scenario_grid():
    """One-factor-at-a-time around the base case, plus stress cases."""
    S = []
    L = BASE
    # A. Linear model (exact optimum known): budget, water, food, price, size, N
    S += [L.with_(name="L base")]
    S += [L.with_(name="L budget 50k", budget=50_000), L.with_(name="L budget 150k", budget=150_000)]
    S += [L.with_(name="L El Nino W1950", rain="elnino"),
          L.with_(name="L El Nino W2600", rain="elnino", water=2_600),
          L.with_(name="L El Nino W1300", rain="elnino", water=1_300)]
    S += [L.with_(name="L corn 15%", corn_min=0.15), L.with_(name="L corn 30%", corn_min=0.30)]
    S += [L.with_(name="L price 0.8", price_mult=0.8), L.with_(name="L price 1.2", price_mult=1.2)]
    S += [scaled(L, 0.5).with_(name="L farm 0.5 ha"), scaled(L, 2.0).with_(name="L farm 2 ha")]
    S += [L.with_(name="L N=10", n_plots=10), L.with_(name="L N=40", n_plots=40)]
    S += [L.with_(name="L stress 50k+ElNino W1300", budget=50_000, rain="elnino", water=1_300)]
    # B. Nonlinear water-stress model, identical plots (exact by enumeration)
    NL = BASE.with_(model="NL", rain="elnino")
    for W in (2_600, 1_950, 1_300):
        S += [NL.with_(name=f"NL El Nino W{W}", water=W)]
    S += [NL.with_(name="NL El Nino W1300 150k", water=1_300, budget=150_000)]
    S += [NL.with_(name="NL El Nino W1300 corn15%", water=1_300, corn_min=0.15)]
    # C. Nonlinear + plot suitability (3 synthetic farm layouts), exact by assignment
    for seed in (1, 2, 3):
        for W in (1_950, 1_300):
            S += [NL.with_(name=f"NL+suit{seed} W{W}", water=W, suitability_seed=seed)]
        S += [NL.with_(name=f"NL+suit{seed} W1300 150k", water=1_300, budget=150_000,
                       suitability_seed=seed)]
    # D. Penalty design (L, El Nino, W1950 is the case where the penalty matters)
    for mode in ("static", "offset"):
        for pm in (0.1, 1.0, 10.0):
            S += [L.with_(name=f"Penalty {mode} x{pm}", rain="elnino",
                          penalty_mode=mode, penalty_mult=pm)]
    return S


def exact_for(inst):
    sc = inst.sc
    if sc.suitability_seed is None:
        return B.milp_exact(inst) if sc.model == "L" else B.enumerate_counts(inst)
    if sc.n_plots <= 25:
        return B.exact_assignment(inst)
    return None


def stats(vals):
    v = np.asarray(vals, dtype=float)
    return v.max(), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, v.min()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--only", default=None, help="substring filter on scenario name")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    params = GAParams()
    run_rows, sum_rows, conv = [], [], {}

    for sc in scenario_grid():
        if a.only and a.only not in sc.name:
            continue
        inst = build_instance(sc)
        ex = exact_for(inst)
        opt = ex["profit"] if ex and ex.get("feasible") else np.nan
        eq, gr = B.equal_split(inst), B.greedy(inst)
        ga_runs, rs_runs = [], []
        for s in range(a.runs):
            g = run_ga(inst, params, seed=s)
            r = B.random_search(inst, n_evals=g["evaluations"], seed=10_000 + s)  # same budget
            ga_runs.append(g); rs_runs.append(r)
            for m, x in (("GA", g), ("Random", r)):
                run_rows.append(dict(scenario=sc.name, method=m, seed=s, profit=round(x["profit"], 2),
                                     feasible=x["feasible"], cost=round(x["cost"], 2),
                                     water=round(x["water"], 2), r=round(x["r"], 4),
                                     counts=" ".join(map(str, x["counts"])),
                                     evaluations=x["evaluations"], runtime_s=round(x["runtime"], 4)))
        conv[sc.name] = [g["history"] for g in ga_runs]

        def block(prefix, runs):
            feas = [x["profit"] for x in runs if x["feasible"]]
            d = {f"{prefix}_feasible_rate": np.mean([x["feasible"] for x in runs])}
            if feas:
                mx, mean, sd, mn = stats(feas)
                d.update({f"{prefix}_best": mx, f"{prefix}_mean": mean, f"{prefix}_sd": sd,
                          f"{prefix}_worst": mn})
                if np.isfinite(opt):
                    gaps = [(opt - p) / abs(opt) * 100 for p in feas]
                    d[f"{prefix}_mean_gap_pct"] = np.mean(gaps)
                    d[f"{prefix}_hit_rate"] = np.mean([g < 1e-6 for g in gaps]) * len(feas) / len(runs)
            d[f"{prefix}_mean_runtime_s"] = np.mean([x["runtime"] for x in runs])
            d[f"{prefix}_mean_evals"] = np.mean([x["evaluations"] for x in runs])
            return d

        row = dict(scenario=sc.name, model=sc.model, rain=sc.rain, budget=sc.budget, water=sc.water,
                   corn_min=sc.corn_min, price=sc.price_mult, farm_ha=sc.farm_ha, plots=sc.n_plots,
                   suit_seed=sc.suitability_seed, penalty=f"{sc.penalty_mode} x{sc.penalty_mult}",
                   exact_method=ex["method"] if ex else "", exact_profit=opt,
                   exact_counts=" ".join(map(str, ex["counts"])) if ex and ex.get("feasible") else "",
                   exact_runtime_s=ex["runtime"] if ex else np.nan,
                   equal_profit=eq["profit"], equal_feasible=eq["feasible"],
                   greedy_profit=gr["profit"], greedy_feasible=gr["feasible"],
                   ga_best_counts=" ".join(map(str, max(ga_runs, key=lambda x: x["fitness"])["counts"])))
        row.update(block("ga", ga_runs)); row.update(block("rs", rs_runs))
        sum_rows.append(row)
        print(f"{sc.name:<28} exact {opt:>10,.0f}  GA mean {row.get('ga_mean', np.nan):>10,.0f} "
              f"feas {row['ga_feasible_rate']:.2f}  RS mean {row.get('rs_mean', np.nan):>10,.0f} "
              f"feas {row['rs_feasible_rate']:.2f}  greedy {gr['profit']:>9,.0f}{'' if gr['feasible'] else '*'}  "
              f"equal {eq['profit']:>9,.0f}{'' if eq['feasible'] else '*'}", flush=True)

    def write(path, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    write(os.path.join(OUT, "runs.csv"), run_rows)
    write(os.path.join(OUT, "summary.csv"), sum_rows)
    plot_convergence(conv)


def plot_convergence(conv, names=("L base", "L El Nino W1950", "NL El Nino W1300", "NL+suit1 W1300")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    names = [n for n in names if n in conv]
    if not names:
        return
    fig, axes = plt.subplots(len(names), 1, figsize=(3.5, 1.6 * len(names)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        H = conv[n]
        L = max(len(h) for h in H)
        A = np.array([np.pad(h, (0, L - len(h)), mode="edge") for h in H])
        A = np.maximum(A, np.percentile(A, 1))       # keep early penalized values on scale
        ax.plot(A.mean(axis=0) / 1000, color="black", lw=1)
        ax.fill_between(np.arange(L), A.min(axis=0) / 1000, A.max(axis=0) / 1000, color="0.8", lw=0)
        ax.set_title(n, fontsize=8)
        ax.set_ylabel("Best fitness (k PHP)")
    axes[-1].set_xlabel("Generation")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"convergence.{ext}"), dpi=300)


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"done in {time.time() - t:.0f} s")
