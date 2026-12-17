"""Steps 6-8: decode chromosomes, total resources, compute profit and fitness.

All functions work on a whole population at once: pop has shape (P, N),
each row is a chromosome, each gene is an option 0..5 for one plot.
"""
import numpy as np

from data import N_OPTIONS, FALLOW


def counts(pop):
    """Step 6, decoding: chromosome -> number of plots per option, shape (P, 6)."""
    pop = np.atleast_2d(pop)
    return np.stack([(pop == k).sum(axis=1) for k in range(N_OPTIONS)], axis=1)


def yield_factor(inst, D):
    """Water-stress yield factor per option for total demand D (shape (P,)).

    r = min(1, W/D); ETa = Peff + r*NI; Ya/Y = 1 - Ky(1 - ETa/ETc)  (FAO-33/66)
    Returns (P, 6) array; fallow column is 0.
    """
    D = np.asarray(D, dtype=float)
    r = np.where(D > inst.sc.water, inst.sc.water / np.maximum(D, 1e-12), 1.0)
    eta = inst.peff[None, :] + r[:, None] * inst.ni_mm[None, :]
    f = 1.0 - inst.ky[None, :] * (1.0 - eta / inst.etc[None, :])
    f = np.clip(f, 0.0, 1.0)
    f[:, FALLOW] = 0.0
    return f, r


def evaluate(inst, pop):
    """Step 7-8: totals and profit for every chromosome.

    Returns dict of arrays (length P): cost, water, profit, counts, r,
    and violation terms V_B, V_W, V_F, V_S, plus fitness and feasible flag.
    """
    pop = np.atleast_2d(pop)
    n = counts(pop)
    cost = n @ inst.cost
    D = n @ inst.water
    sc = inst.sc
    # suitability of each plot for the crop it was given, shape (P, N)
    S = inst.suit[np.arange(pop.shape[1])[None, :], pop]
    if sc.model == "L":
        rev_plot = inst.revenue[pop] * S
        r = np.ones(len(pop))
    else:
        f, r = yield_factor(inst, D)
        rev_plot = (inst.revenue[None, :] * f)[np.arange(len(pop))[:, None], pop] * S
    revenue = rev_plot.sum(axis=1)
    profit = revenue - cost

    N = pop.shape[1]
    V_B = np.maximum(0.0, cost - sc.budget) / sc.budget
    V_W = (np.maximum(0.0, D - sc.water) / sc.water) if sc.model == "L" else np.zeros(len(pop))
    V_F = np.maximum(0, inst.corn_min_plots - n[:, 0]) / N
    V_S = np.maximum(0, n[:, :5] - inst.cap).sum(axis=1) / N
    viol = V_B + V_W + V_F + V_S
    infeasible = viol > 1e-12
    if sc.penalty_mode == "offset":
        # every infeasible plan scores below every feasible plan with profit >= 0,
        # and the normalized violation still ranks infeasible plans
        fitness = profit - inst.M * (viol + infeasible)
    else:
        fitness = profit - inst.M * viol
    return dict(cost=cost, water=D, profit=profit, counts=n, r=r,
                V_B=V_B, V_W=V_W, V_F=V_F, V_S=V_S,
                fitness=fitness, feasible=~infeasible)


def evaluate_counts(inst, n):
    """Same as evaluate(), for identical plots given only count vectors (K, 6)."""
    n = np.atleast_2d(n)
    sc = inst.sc
    cost = n @ inst.cost
    D = n @ inst.water
    if sc.model == "L":
        revenue = n @ inst.revenue
        r = np.ones(len(n))
    else:
        f, r = yield_factor(inst, D)
        revenue = (n * inst.revenue[None, :] * f).sum(axis=1)
    profit = revenue - cost
    feas = (cost <= sc.budget + 1e-9) & (n[:, 0] >= inst.corn_min_plots) & \
           (n[:, :5] <= inst.cap).all(axis=1)
    if sc.model == "L":
        feas &= D <= sc.water + 1e-9
    return dict(cost=cost, water=D, profit=profit, r=r, feasible=feas)
