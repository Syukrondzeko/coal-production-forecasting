"""Grid search, PSO and GA over the same space and the same evaluation budget."""
import itertools, time
import numpy as np
from . import config as C
from .model import decode, fitness

KEYS = list(C.SPACE)
LO = np.array([C.SPACE[k][0] for k in KEYS], float)
HI = np.array([C.SPACE[k][1] for k in KEYS], float)


class Stop(Exception):
    """raised when ACCOUNTING=trained and BUDGET distinct models have been trained"""


class Evaluator:
    """caches identical (decoded) configurations; records history and best-so-far"""
    def __init__(self, D, seed):
        self.D, self.seed, self.cache, self.history = D, seed, {}, []
        self.best = (np.inf, None)
        self.t0 = time.perf_counter()

    def __call__(self, pos):
        if C.ACCOUNTING == "trained" and (len(self.cache) >= C.BUDGET or
                                          len(self.history) >= C.MAX_PROPOSALS * C.BUDGET):
            raise Stop
        hp = decode(dict(zip(KEYS, pos)))
        key = tuple(hp.values())
        new = key not in self.cache
        if new:
            self.cache[key] = fitness(hp, self.D, self.seed)
        f, ep = self.cache[key]
        if f < self.best[0]:
            self.best = (f, hp)
        self.history.append(dict(**hp, val_rmse=f, epochs=ep, new=new, best_so_far=self.best[0],
                                 elapsed=time.perf_counter() - self.t0))
        return f


def _rounds(n):
    """number of generations/iterations: fixed, or open-ended until Stop when ACCOUNTING=trained"""
    return n if C.ACCOUNTING != "trained" else 10 ** 6


def grid_search(D, seed):
    ev = Evaluator(D, seed)
    try:
        for combo in itertools.product(*[C.GRID[k] for k in KEYS]):
            ev(np.array(combo, float))
    except Stop:
        pass
    return ev


def random_search(D, seed):
    """uniform sampling of the same ranges (learning rate on log scale), Bergstra & Bengio (2012)"""
    rng = np.random.default_rng(seed); ev = Evaluator(D, seed)
    try:
        for _ in range(_rounds(C.BUDGET)):
            ev(LO + rng.random(len(KEYS)) * (HI - LO))
    except Stop:
        pass
    return ev


def pso(D, seed):
    p = C.PSO; rng = np.random.default_rng(seed); ev = Evaluator(D, seed)
    n, d = p["particles"], len(KEYS)
    vmax = p["vmax_frac"] * (HI - LO)
    x = LO + rng.random((n, d)) * (HI - LO)
    v = rng.uniform(-vmax, vmax, (n, d))
    pbest, pf = x.copy(), np.array([ev(xi) for xi in x])
    g = pbest[pf.argmin()].copy()
    try:
        for _ in range(_rounds(p["iterations"]) - 1):
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            v = np.clip(p["w"] * v + p["c1"] * r1 * (pbest - x) + p["c2"] * r2 * (g - x), -vmax, vmax)
            x = np.clip(x + v, LO, HI)
            f = np.array([ev(xi) for xi in x])
            imp = f < pf
            pbest[imp], pf[imp] = x[imp], f[imp]
            g = pbest[pf.argmin()].copy()
    except Stop:
        pass
    return ev


def ga(D, seed):
    p = C.GA; rng = np.random.default_rng(seed); ev = Evaluator(D, seed)
    n, d = p["population"], len(KEYS)
    pop = LO + rng.random((n, d)) * (HI - LO)
    fit = np.array([ev(ind) for ind in pop])
    try:
        _ga_loop(p, rng, ev, n, d, pop, fit)
    except Stop:
        pass
    return ev


def _ga_loop(p, rng, ev, n, d, pop, fit):
    def tournament():
        idx = rng.choice(n, p["tournament"], replace=False)
        return pop[idx[fit[idx].argmin()]]

    for _ in range(_rounds(p["generations"]) - 1):
        elite = pop[np.argsort(fit)[:p["elite"]]]
        kids = []
        while len(kids) < n - p["elite"]:
            a, b = tournament(), tournament()
            if rng.random() < p["crossover"]:                   # arithmetic (blend) crossover
                alpha = rng.random(d)
                a = alpha * a + (1 - alpha) * b
            mut = rng.random(d) < p["mutation"]                   # Gaussian mutation
            a = np.clip(a + mut * rng.normal(0, 0.1 * (HI - LO)), LO, HI)
            kids.append(a)
        pop = np.vstack([elite, kids])
        fit = np.array([ev(ind) for ind in pop])   # elite re-evaluated from cache -> population x generations evaluations


METHODS = {"Grid search": grid_search, "GA": ga, "PSO": pso, "Random search": random_search}
