"""Baselines and exact solvers used to judge the GA.

equal_split     farmer-style: same number of plots for each crop
greedy          rank crops by net return per ha, fill each up to the cap
random_search   same number of evaluations as the GA, best plan kept
milp_exact      exact optimum of the linear model (scipy.optimize.milp, counts)
enumerate_counts exact optimum for identical plots (all count vectors), L or NL
exact_assignment exact optimum for NL with plot suitability: for every count
                 vector the best plot-to-crop matching is an assignment problem
brute_force     every chromosome (only for small N, e.g. N = 10)
"""
import itertools
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from data import FALLOW, N_OPTIONS
from model import evaluate, evaluate_counts


def plan_from_counts(n):
    """Turn a count vector into a chromosome (plots filled in crop order)."""
    return np.repeat(np.arange(N_OPTIONS), np.asarray(n, dtype=int))


def _result(inst, plan, name, t0, evals=None):
    ev = evaluate(inst, np.asarray(plan)[None, :])
    return dict(method=name, best=np.asarray(plan), profit=float(ev["profit"][0]),
                fitness=float(ev["fitness"][0]), feasible=bool(ev["feasible"][0]),
                cost=float(ev["cost"][0]), water=float(ev["water"][0]),
                r=float(ev["r"][0]), counts=ev["counts"][0],
                evaluations=evals, runtime=time.perf_counter() - t0)


def equal_split(inst):
    t0 = time.perf_counter()
    N = inst.sc.n_plots
    n = np.zeros(N_OPTIONS, dtype=int)
    n[:5] = N // 5
    n[FALLOW] = N - n[:5].sum()
    return _result(inst, plan_from_counts(n), "Equal split", t0, 1)


def greedy(inst):
    """Corn minimum first, then crops by net return/ha, each up to the cap,
    adding one plot at a time while budget (and water in L) still allow."""
    t0 = time.perf_counter()
    sc = inst.sc
    N = sc.n_plots
    n = np.zeros(N_OPTIONS, dtype=int)
    cost = water = 0.0

    def fits(k):
        ok = cost + inst.cost[k] <= sc.budget + 1e-9
        if sc.model == "L":
            ok &= water + inst.water[k] <= sc.water + 1e-9
        return ok and n[k] < inst.cap and n[:5].sum() < N

    for _ in range(inst.corn_min_plots):
        if fits(0):
            n[0] += 1; cost += inst.cost[0]; water += inst.water[0]
    for k in np.argsort(-inst.profit[:5]):
        while fits(k):
            n[k] += 1; cost += inst.cost[k]; water += inst.water[k]
    n[FALLOW] = N - n[:5].sum()
    return _result(inst, plan_from_counts(n), "Greedy", t0, None)


def random_search(inst, n_evals=30_000, seed=0, batch=5_000):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best, best_fit, done = None, -np.inf, 0
    while done < n_evals:
        b = min(batch, n_evals - done)
        pop = rng.integers(0, N_OPTIONS, size=(b, inst.sc.n_plots))
        fit = evaluate(inst, pop)["fitness"]
        i = int(np.argmax(fit))
        if fit[i] > best_fit:
            best, best_fit = pop[i].copy(), fit[i]
        done += b
    return _result(inst, best, "Random search", t0, n_evals)


def milp_exact(inst):
    """Exact optimum of the linear model over integer counts n_0..n_5."""
    assert inst.sc.model == "L" and inst.sc.suitability_seed is None
    t0 = time.perf_counter()
    sc = inst.sc
    c = -inst.profit                                     # milp minimizes
    A = np.vstack([np.ones(N_OPTIONS), inst.cost, inst.water])
    lb = [sc.n_plots, -np.inf, -np.inf]
    ub = [sc.n_plots, sc.budget, sc.water]
    lo = np.zeros(N_OPTIONS); hi = np.full(N_OPTIONS, sc.n_plots, dtype=float)
    hi[:5] = inst.cap
    lo[0] = inst.corn_min_plots
    res = milp(c, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(N_OPTIONS), bounds=Bounds(lo, hi))
    if not res.success:
        return dict(method="MILP", feasible=False, profit=np.nan, runtime=time.perf_counter() - t0)
    n = np.round(res.x).astype(int)
    return _result(inst, plan_from_counts(n), "MILP (exact)", t0, None)


def all_count_vectors(N, k=N_OPTIONS):
    """All (n_0..n_{k-1}) with sum N: C(N+k-1, k-1) vectors (53,130 for N=20)."""
    out = []
    for bars in itertools.combinations(range(N + k - 1), k - 1):
        prev, v = -1, []
        for b in bars:
            v.append(b - prev - 1); prev = b
        v.append(N + k - 1 - prev - 1)
        out.append(v)
    return np.array(out)


def enumerate_counts(inst):
    """Exact optimum for identical plots (L or NL) by checking every count vector."""
    assert inst.sc.suitability_seed is None
    t0 = time.perf_counter()
    V = all_count_vectors(inst.sc.n_plots)
    ev = evaluate_counts(inst, V)
    prof = np.where(ev["feasible"], ev["profit"], -np.inf)
    i = int(np.argmax(prof))
    r = _result(inst, plan_from_counts(V[i]), "Enumeration (exact)", t0, len(V))
    r["n_feasible"] = int(ev["feasible"].sum())
    return r


def exact_assignment(inst):
    """Exact NL optimum WITH plot suitability.

    For a fixed count vector, cost, water demand D and delivery fraction r are
    fixed, so only the matching of plots to crops is left. Maximizing
    sum_j s_jk * revenue_k(r) is an assignment problem (Hungarian method).
    We solve it for every feasible count vector and keep the best.
    """
    t0 = time.perf_counter()
    N = inst.sc.n_plots
    V = all_count_vectors(N)
    ev = evaluate_counts(inst, V)                 # feasibility only depends on counts
    V = V[ev["feasible"]]
    from model import yield_factor
    f, _ = yield_factor(inst, V @ inst.water) if inst.sc.model == "NL" else (np.ones((len(V), N_OPTIONS)), None)
    best_p, best_plan = -np.inf, None
    for v, fv in zip(V, f):
        cols = np.repeat(np.arange(N_OPTIONS), v)        # one column per slot
        gain = inst.suit[:, cols] * (inst.revenue * fv)[cols][None, :]
        rows, cidx = linear_sum_assignment(gain, maximize=True)
        p = gain[rows, cidx].sum() - v @ inst.cost
        if p > best_p:
            best_p = p
            plan = np.empty(N, dtype=int); plan[rows] = cols[cidx]
            best_plan = plan
    r = _result(inst, best_plan, "Exact (assignment)", t0, len(V))
    r["n_feasible"] = len(V)
    return r


def brute_force(inst, chunk=2_000_000):
    """Every chromosome (6^N). Only for small N (N = 10 -> 60.5 million plans)."""
    t0 = time.perf_counter()
    N = inst.sc.n_plots
    total = N_OPTIONS ** N
    powers = N_OPTIONS ** np.arange(N - 1, -1, -1)
    best, best_fit = None, -np.inf
    for start in range(0, total, chunk):
        ids = np.arange(start, min(start + chunk, total))
        pop = (ids[:, None] // powers[None, :]) % N_OPTIONS
        ev = evaluate(inst, pop)
        fit = np.where(ev["feasible"], ev["profit"], -np.inf)
        i = int(np.argmax(fit))
        if fit[i] > best_fit:
            best, best_fit = pop[i].copy(), fit[i]
    return _result(inst, best, "Brute force (exact)", t0, total)
