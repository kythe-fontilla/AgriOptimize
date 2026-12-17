"""Steps 5 and 9-12: the genetic algorithm.

Integer encoding (gene = option 0..5 per plot), tournament selection (k=3),
one-point crossover (p=0.8), random-reset mutation, elitism (2 kept).
Stops at max_gen generations or after `patience` generations with no
improvement of the best fitness.
"""
import time
from dataclasses import dataclass

import numpy as np

from data import N_OPTIONS
from model import evaluate


@dataclass
class GAParams:
    pop_size: int = 100
    max_gen: int = 300
    patience: int = 50
    tournament_k: int = 3
    p_cross: float = 0.8
    p_mut: float = 0.05          # per gene (= 1/N for N = 20)
    elite: int = 2


def tournament(fit, k, n_select, rng):
    """Step 9: pick n_select parent indices; each is the best of k random picks."""
    cand = rng.integers(0, len(fit), size=(n_select, k))
    return cand[np.arange(n_select), np.argmax(fit[cand], axis=1)]


def one_point_crossover(p1, p2, p_cross, rng):
    """Step 10: children swap tails after a random cut point (with prob p_cross)."""
    P, N = p1.shape
    cut = rng.integers(1, N, size=P)                 # cut in 1..N-1
    do = rng.random(P) < p_cross
    mask = (np.arange(N)[None, :] >= cut[:, None]) & do[:, None]
    c1 = np.where(mask, p2, p1)
    c2 = np.where(mask, p1, p2)
    return c1, c2


def mutate(pop, p_mut, rng):
    """Step 11: each gene is reset to a random option with probability p_mut."""
    m = rng.random(pop.shape) < p_mut
    return np.where(m, rng.integers(0, N_OPTIONS, size=pop.shape), pop)


def run_ga(inst, params=GAParams(), seed=0, record=True):
    rng = np.random.default_rng(seed)
    N = inst.sc.n_plots
    P = params.pop_size
    t0 = time.perf_counter()

    pop = rng.integers(0, N_OPTIONS, size=(P, N))      # Step 5: random init
    ev = evaluate(inst, pop)
    fit = ev["fitness"]
    n_eval = P
    best_i = int(np.argmax(fit))
    best, best_fit = pop[best_i].copy(), fit[best_i]
    history = [best_fit] if record else None
    mean_hist = [fit.mean()] if record else None
    stall = 0
    gen = 0
    for gen in range(1, params.max_gen + 1):
        order = np.argsort(-fit)
        elites = pop[order[:params.elite]]             # Step 12: elitism
        n_child = P - params.elite
        n_pairs = (n_child + 1) // 2
        idx = tournament(fit, params.tournament_k, 2 * n_pairs, rng)
        c1, c2 = one_point_crossover(pop[idx[:n_pairs]], pop[idx[n_pairs:]],
                                     params.p_cross, rng)
        children = np.concatenate([c1, c2])[:n_child]
        children = mutate(children, params.p_mut, rng)
        pop = np.concatenate([elites, children])
        ev = evaluate(inst, pop)
        fit = ev["fitness"]
        n_eval += n_child
        i = int(np.argmax(fit))
        if fit[i] > best_fit + 1e-9:
            best, best_fit, stall = pop[i].copy(), fit[i], 0
        else:
            stall += 1
        if record:
            history.append(best_fit)
            mean_hist.append(fit.mean())
        if stall >= params.patience:
            break
    final = evaluate(inst, best[None, :])
    return dict(best=best, fitness=float(best_fit),
                profit=float(final["profit"][0]), feasible=bool(final["feasible"][0]),
                cost=float(final["cost"][0]), water=float(final["water"][0]),
                r=float(final["r"][0]), counts=final["counts"][0],
                generations=gen, evaluations=n_eval,
                runtime=time.perf_counter() - t0,
                history=np.array(history) if record else None,
                mean_history=np.array(mean_hist) if record else None)
