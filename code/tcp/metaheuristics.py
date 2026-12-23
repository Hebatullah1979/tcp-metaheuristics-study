"""Metaheuristics for TCP under an identical fitness-evaluation budget.

Representations
---------------
* GA works directly on permutations (order crossover + insertion/swap
  mutation), the classical TCP encoding (Li et al., 2007).
* All continuous algorithms (PSO, DE, GWO, WOA, HHO, AO) use the random-key
  encoding: a vector x in [0, 1]^n decodes to the ordering argsort(-x).
  This is the encoding used by the metaphor-based TCP papers we evaluate.

Fairness rules
--------------
* Every call to the fitness function counts against the same budget,
  including the extra evaluations some algorithms (e.g. HHO dives) perform.
* Time-dependent parameters use progress = evals_used / budget, so every
  algorithm sees the same schedule regardless of evaluations per iteration.
* Initial populations are drawn from the same generator for a given seed.
  With init="seeded", one individual encodes the Additional Greedy order.
"""
from __future__ import annotations

import math

import numpy as np

from .core import WeightedSubject


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Counts evaluations, tracks best-so-far, stops at the budget."""

    def __init__(self, subject: WeightedSubject, budget: int, checkpoints=20):
        self.s = subject
        self.budget = budget
        self.used = 0
        self.best_f = -np.inf
        self.best_order = None
        marks = np.unique(np.linspace(1, budget, checkpoints).astype(int))
        self._marks = set(marks.tolist())
        self.history = []          # (evals, best_f)

    @property
    def progress(self) -> float:
        return min(1.0, self.used / self.budget)

    def order(self, order: np.ndarray) -> float:
        if self.used >= self.budget:
            raise BudgetExhausted
        f = self.s.apmc(order)
        self.used += 1
        if f > self.best_f:
            self.best_f, self.best_order = f, order.copy()
        if self.used in self._marks:
            self.history.append((self.used, self.best_f))
        return f

    def keys(self, x: np.ndarray) -> float:
        return self.order(decode(x))


def decode(x: np.ndarray) -> np.ndarray:
    return np.argsort(-x, kind="stable")


def encode(order: np.ndarray) -> np.ndarray:
    """Random keys whose decoding is exactly `order`."""
    n = len(order)
    x = np.empty(n)
    x[order] = np.linspace(1.0, 0.0, n, endpoint=False)
    return x


def levy(rng, size, beta=1.5):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return 0.01 * u / np.abs(v) ** (1 / beta)


def _init_keys(rng, pop, n, seed_order):
    X = rng.random((pop, n))
    if seed_order is not None:
        X[0] = encode(seed_order)
    return X


def _eval_pop(ev: Evaluator, X: np.ndarray) -> np.ndarray:
    return np.array([ev.keys(x) for x in X])


# --------------------------------------------------------------------------
# Classical algorithms
# --------------------------------------------------------------------------
def ga(ev: Evaluator, rng, pop=30, seed_order=None, pc=0.9, pm=0.2, tour=3):
    """Permutation GA: tournament selection, OX crossover, insertion+swap
    mutation, elitism of 1 (as in Li et al., 2007)."""
    n = ev.s.n
    P = [rng.permutation(n) for _ in range(pop)]
    if seed_order is not None:
        P[0] = seed_order.copy()
    F = np.array([ev.order(p) for p in P])
    while True:
        elite = int(np.argmax(F))
        newP, newF = [P[elite]], [F[elite]]
        while len(newP) < pop:
            a = _tournament(rng, F, tour)
            b = _tournament(rng, F, tour)
            c = _ox(rng, P[a], P[b]) if rng.random() < pc else P[a].copy()
            if rng.random() < pm:
                c = _mutate(rng, c)
            newP.append(c)
            newF.append(ev.order(c))
        P, F = newP, np.array(newF)


def _tournament(rng, F, k):
    idx = rng.integers(0, len(F), k)
    return int(idx[np.argmax(F[idx])])


def _ox(rng, p1, p2):
    n = len(p1)
    i, j = sorted(rng.integers(0, n, 2))
    child = -np.ones(n, dtype=np.int64)
    child[i:j + 1] = p1[i:j + 1]
    used = np.zeros(n, dtype=bool)
    used[p1[i:j + 1]] = True
    fill = p2[~used[p2]]
    pos = np.r_[np.arange(j + 1, n), np.arange(0, i)]
    child[pos] = fill
    return child


def _mutate(rng, c):
    n = len(c)
    i, j = rng.integers(0, n, 2)
    if rng.random() < 0.5:                 # swap
        c[i], c[j] = c[j], c[i]
        return c
    v = c[i]                               # insertion
    c = np.delete(c, i)
    return np.insert(c, j, v)


def pso(ev: Evaluator, rng, pop=30, seed_order=None, w=0.729, c1=1.49445, c2=1.49445):
    """Standard inertia-weight PSO (Shi & Eberhart, 1998), random keys."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    V = rng.uniform(-0.1, 0.1, (pop, n))
    F = _eval_pop(ev, X)
    Pb, PbF = X.copy(), F.copy()
    g = int(np.argmax(PbF))
    while True:
        r1, r2 = rng.random((pop, n)), rng.random((pop, n))
        V = w * V + c1 * r1 * (Pb - X) + c2 * r2 * (Pb[g] - X)
        np.clip(V, -0.2, 0.2, out=V)
        X = np.clip(X + V, 0, 1)
        for i in range(pop):
            f = ev.keys(X[i])
            if f > PbF[i]:
                Pb[i], PbF[i] = X[i].copy(), f
        g = int(np.argmax(PbF))


def de(ev: Evaluator, rng, pop=30, seed_order=None, F_=0.5, CR=0.9):
    """DE/rand/1/bin (Storn & Price, 1997), random keys."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    F = _eval_pop(ev, X)
    while True:
        for i in range(pop):
            a, b, c = rng.choice([k for k in range(pop) if k != i], 3, replace=False)
            mutant = np.clip(X[a] + F_ * (X[b] - X[c]), 0, 1)
            mask = rng.random(n) < CR
            mask[rng.integers(n)] = True
            trial = np.where(mask, mutant, X[i])
            f = ev.keys(trial)
            if f >= F[i]:
                X[i], F[i] = trial, f


# --------------------------------------------------------------------------
# Metaphor-based algorithms (implemented from the original papers)
# --------------------------------------------------------------------------
def gwo(ev: Evaluator, rng, pop=30, seed_order=None):
    """Grey Wolf Optimizer (Mirjalili et al., 2014)."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    F = _eval_pop(ev, X)
    while True:
        idx = np.argsort(-F)[:3]
        leaders = X[idx].copy()
        a = 2 - 2 * ev.progress
        for i in range(pop):
            parts = []
            for L in leaders:
                A = 2 * a * rng.random(n) - a
                C = 2 * rng.random(n)
                parts.append(L - A * np.abs(C * L - X[i]))
            X[i] = np.clip(sum(parts) / 3, 0, 1)
            F[i] = ev.keys(X[i])


def woa(ev: Evaluator, rng, pop=30, seed_order=None, b=1.0):
    """Whale Optimization Algorithm (Mirjalili & Lewis, 2016)."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    F = _eval_pop(ev, X)
    best = X[int(np.argmax(F))].copy()
    bestF = F.max()
    while True:
        a = 2 - 2 * ev.progress
        for i in range(pop):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            if rng.random() < 0.5:
                ref = best if abs(A) < 1 else X[rng.integers(pop)]
                X[i] = ref - A * np.abs(C * ref - X[i])
            else:
                l = rng.uniform(-1, 1)
                X[i] = np.abs(best - X[i]) * math.exp(b * l) * math.cos(2 * math.pi * l) + best
            np.clip(X[i], 0, 1, out=X[i])
            F[i] = ev.keys(X[i])
            if F[i] > bestF:
                best, bestF = X[i].copy(), F[i]


def hho(ev: Evaluator, rng, pop=30, seed_order=None):
    """Harris Hawks Optimization (Heidari et al., 2019)."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    F = _eval_pop(ev, X)
    b = int(np.argmax(F))
    rabbit, rabbitF = X[b].copy(), F[b]
    while True:
        Xm = X.mean(axis=0)
        for i in range(pop):
            E = 2 * rng.uniform(-1, 1) * (1 - ev.progress)
            if abs(E) >= 1:                               # exploration
                if rng.random() >= 0.5:
                    Xr = X[rng.integers(pop)]
                    new = Xr - rng.random() * np.abs(Xr - 2 * rng.random() * X[i])
                else:
                    new = (rabbit - Xm) - rng.random() * rng.random(n)
            else:                                         # exploitation
                r = rng.random()
                J = 2 * (1 - rng.random())
                if r >= 0.5 and abs(E) >= 0.5:            # soft besiege
                    new = (rabbit - X[i]) - E * np.abs(J * rabbit - X[i])
                elif r >= 0.5:                            # hard besiege
                    new = rabbit - E * np.abs(rabbit - X[i])
                else:                                     # rapid dives
                    base = X[i] if abs(E) >= 0.5 else Xm
                    Y = np.clip(rabbit - E * np.abs(J * rabbit - base), 0, 1)
                    fY = ev.keys(Y)
                    if fY > F[i]:
                        new = Y
                    else:
                        Z = np.clip(Y + rng.random(n) * levy(rng, n), 0, 1)
                        fZ = ev.keys(Z)
                        new = Z if fZ > F[i] else X[i]
            X[i] = np.clip(new, 0, 1)
            F[i] = ev.keys(X[i])
            if F[i] > rabbitF:
                rabbit, rabbitF = X[i].copy(), F[i]


def ao(ev: Evaluator, rng, pop=30, seed_order=None, alpha=0.1, delta=0.1):
    """Aquila Optimizer (Abualigah et al., 2021), greedy replacement."""
    n = ev.s.n
    X = _init_keys(rng, pop, n, seed_order)
    F = _eval_pop(ev, X)
    b = int(np.argmax(F))
    best, bestF = X[b].copy(), F[b]
    D1 = np.arange(1, n + 1)
    U, omega, theta1 = 0.00565, 0.005, 3 * math.pi / 2
    while True:
        t = ev.progress
        Xm = X.mean(axis=0)
        for i in range(pop):
            if t <= 2 / 3:
                if rng.random() < 0.5:                    # expanded exploration
                    new = best * (1 - t) + (Xm - best * rng.random())
                else:                                     # narrowed exploration
                    r = rng.integers(1, 21) + U * D1
                    theta = -omega * D1 + theta1
                    y, x = r * np.cos(theta), r * np.sin(theta)
                    new = best * levy(rng, n) + X[rng.integers(pop)] + (y - x) * rng.random()
            else:
                if rng.random() < 0.5:                    # expanded exploitation
                    new = (best - Xm) * alpha - rng.random() + rng.random(n) * delta
                else:                                     # narrowed exploitation
                    # Quality function uses iteration counts as in the paper:
                    # QF(t) = t^((2*rand - 1) / (1 - T)^2)
                    T_it = max(2.0, ev.budget / pop)
                    t_it = max(1.0, ev.used / pop)
                    QF = t_it ** ((2 * rng.random() - 1) / (1 - T_it) ** 2)
                    G1 = 2 * rng.random() - 1
                    G2 = 2 * (1 - t)
                    new = QF * best - G1 * X[i] * rng.random() - G2 * levy(rng, n) \
                        + rng.random() * G1
            new = np.clip(new, 0, 1)
            f = ev.keys(new)
            if f > F[i]:
                X[i], F[i] = new, f
                if f > bestF:
                    best, bestF = new.copy(), f


def random_search(ev: Evaluator, rng, pop=30, seed_order=None):
    """Random search: evaluate uniformly random orderings, keep the best
    (added for the rerun of 5 Dec 2026 as the reference for any search)."""
    n = ev.s.n
    if seed_order is not None:
        ev.order(seed_order)
    while True:
        ev.order(rng.permutation(n))


ALGORITHMS = {
    "RandomSearch": random_search,
    "GA": ga, "PSO": pso, "DE": de,
    "GWO": gwo, "WOA": woa, "HHO": hho, "AO": ao,
}
CLASSICAL = {"GA", "PSO", "DE"}


def run(name: str, subject: WeightedSubject, budget: int, seed: int,
        pop: int = 30, seed_order: np.ndarray | None = None):
    """Run one algorithm once; returns (best_order, best_fitness, history, evals)."""
    rng = np.random.default_rng(seed)
    ev = Evaluator(subject, budget)
    try:
        ALGORITHMS[name](ev, rng, pop=pop, seed_order=seed_order)
    except BudgetExhausted:
        pass
    return ev.best_order, ev.best_f, ev.history, ev.used
