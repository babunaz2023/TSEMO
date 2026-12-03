"""
TSEMO - Thompson Sampling Efficient Multi-objective Optimization
=================================================================

Implementation of the algorithm from:
    E. Bradford, A. M. Schweidtmann, A. Lapkin (2018),
    "Efficient multiobjective optimization employing Gaussian processes,
    spectral sampling and a genetic algorithm",
    Journal of Global Optimization 71, 407-438.

Algorithm (one iteration):
    1. Fit one Gaussian process (GP) per objective to the data (X, Y).
    2. Draw one approximate sample function from each GP posterior using
       spectral sampling (random Fourier features).
    3. Run NSGA-II on the (cheap, analytic) sampled functions to get an
       approximate Pareto set of the *sample*.
    4. From that Pareto set, choose the point(s) giving the largest
       hypervolume improvement over the current observed Pareto front.
    5. Evaluate the true (expensive) objectives there and add to the data.

All objectives are MINIMISED.

Dependencies: numpy, scipy, scikit-learn

All public names are re-exported from the ``tsemo`` package.
"""

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel, WhiteKernel


# ---------------------------------------------------------------------------
# Pareto utilities
# ---------------------------------------------------------------------------
def non_dominated_mask(Y):
    """Boolean mask of non-dominated rows of Y (minimisation)."""
    n = Y.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominates_i = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
        if dominates_i.any():
            mask[i] = False
    return mask


def hypervolume(P, ref):
    """Exact hypervolume (minimisation) of point set P w.r.t. reference point ref.
    2-D: sweep line. >2-D: recursive slicing along the last objective."""
    P = np.asarray(P, dtype=float)
    if P.size == 0:
        return 0.0
    P = P[np.all(P < ref, axis=1)]
    if P.shape[0] == 0:
        return 0.0
    P = P[non_dominated_mask(P)]
    d = P.shape[1]
    if d == 1:
        return float(ref[0] - P[:, 0].min())
    if d == 2:
        P = P[np.argsort(P[:, 0])]
        hv, prev_y = 0.0, ref[1]
        for x, y in P:
            if y < prev_y:
                hv += (ref[0] - x) * (prev_y - y)
                prev_y = y
        return hv
    # d > 2: slice along last dimension
    P = P[np.argsort(P[:, -1])]
    hv = 0.0
    for i in range(P.shape[0]):
        upper = P[i + 1, -1] if i + 1 < P.shape[0] else ref[-1]
        height = upper - P[i, -1]
        if height > 0:
            hv += height * hypervolume(P[: i + 1, :-1], ref[:-1])
    return hv


# ---------------------------------------------------------------------------
# NSGA-II (real coded, SBX crossover + polynomial mutation)
# ---------------------------------------------------------------------------
def fast_non_dominated_sort(F):
    n = F.shape[0]
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        le = np.all(F[p] <= F, axis=1)
        lt = np.any(F[p] < F, axis=1)
        S[p] = list(np.where(le & lt)[0])
        ge = np.all(F <= F[p], axis=1)
        gt = np.any(F < F[p], axis=1)
        n_dom[p] = np.sum(ge & gt)
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1], rank


def crowding_distance(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        idx = np.argsort(F[:, j])
        d[idx[0]] = d[idx[-1]] = np.inf
        span = F[idx[-1], j] - F[idx[0], j]
        if span == 0:
            continue
        d[idx[1:-1]] += (F[idx[2:], j] - F[idx[:-2], j]) / span
    return d


def nsga2(func, lb, ub, pop_size=100, n_gen=100, eta_c=15, eta_m=20, rng=None):
    """Minimise vector function func(X)->F (vectorised over rows) on box [lb, ub].
    Returns the final population X and objective values F (first front first)."""
    rng = np.random.default_rng(rng)
    d = len(lb)
    pop_size += pop_size % 2
    X = lb + (ub - lb) * rng.random((pop_size, d))
    F = func(X)

    def select_survivors(X, F, k):
        fronts, _ = fast_non_dominated_sort(F)
        chosen = []
        rank = np.empty(X.shape[0], dtype=int)
        crowd = np.empty(X.shape[0])
        for r, fr in enumerate(fronts):
            fr = np.array(fr)
            cd = crowding_distance(F[fr])
            rank[fr], crowd[fr] = r, cd
            if len(chosen) + len(fr) <= k:
                chosen.extend(fr)
            else:
                order = fr[np.argsort(-cd)]
                chosen.extend(order[: k - len(chosen)])
                break
        chosen = np.array(chosen)
        return X[chosen], F[chosen], rank[chosen], crowd[chosen]

    X, F, rank, crowd = select_survivors(X, F, pop_size)
    for _ in range(n_gen):
        # binary tournament
        a, b = rng.integers(0, pop_size, (2, pop_size))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        parents = X[np.where(better, a, b)]

        # SBX crossover
        p1, p2 = parents[0::2], parents[1::2]
        u = rng.random(p1.shape)
        beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                        (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        do_cx = rng.random((p1.shape[0], 1)) < 0.9
        c1 = np.where(do_cx, 0.5 * ((1 + beta) * p1 + (1 - beta) * p2), p1)
        c2 = np.where(do_cx, 0.5 * ((1 - beta) * p1 + (1 + beta) * p2), p2)
        children = np.vstack([c1, c2])

        # polynomial mutation
        mut = rng.random(children.shape) < 1.0 / d
        u = rng.random(children.shape)
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                         1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
        children = np.where(mut, children + delta * (ub - lb), children)
        children = np.clip(children, lb, ub)

        Fc = func(children)
        X, F, rank, crowd = select_survivors(np.vstack([X, children]),
                                             np.vstack([F, Fc]), pop_size)
    return X, F


# ---------------------------------------------------------------------------
# GP + spectral (random Fourier feature) sampling
# ---------------------------------------------------------------------------
class SpectralGPSample:
    """Fits a GP to (X, y) and draws an analytic approximate posterior sample
    f(x) = phi(x)^T theta using random Fourier features."""

    def __init__(self, X, y, kernel="matern52", n_features=500, rng=None):
        self.rng = np.random.default_rng(rng)
        self.y_mean, self.y_std = y.mean(), y.std() if y.std() > 0 else 1.0
        ys = (y - self.y_mean) / self.y_std
        d = X.shape[1]

        if kernel == "rbf":
            base = RBF(length_scale=np.ones(d), length_scale_bounds=(1e-3, 1e3))
        else:
            nu = {"matern52": 2.5, "matern32": 1.5, "matern12": 0.5}[kernel]
            base = Matern(length_scale=np.ones(d), length_scale_bounds=(1e-3, 1e3), nu=nu)
        k = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(1e-4, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=5,
                                      random_state=int(self.rng.integers(1 << 31)))
        gp.fit(X, ys)
        self.gp = gp

        sf2 = gp.kernel_.k1.k1.constant_value
        ell = np.atleast_1d(gp.kernel_.k1.k2.length_scale)
        sn2 = max(gp.kernel_.k2.noise_level, 1e-8)

        # Spectral density of the kernel: Gaussian for RBF, Student-t (2*nu dof) for Matern
        m = n_features
        Z = self.rng.standard_normal((m, d))
        if kernel == "rbf":
            W = Z / ell
        else:
            u = self.rng.chisquare(2 * nu, size=(m, 1))
            W = Z * np.sqrt(2 * nu / u) / ell
        b = self.rng.uniform(0, 2 * np.pi, m)
        self.W, self.b, self.scale = W, b, np.sqrt(2 * sf2 / m)

        # Bayesian linear regression posterior over feature weights
        Phi = self._features(X)
        A = Phi.T @ Phi / sn2 + np.eye(m)
        L = np.linalg.cholesky(A + 1e-10 * np.eye(m))
        mean = np.linalg.solve(L.T, np.linalg.solve(L, Phi.T @ ys / sn2))
        # theta ~ N(mean, A^{-1}):  theta = mean + L^{-T} z
        self.theta = mean + np.linalg.solve(L.T, self.rng.standard_normal(m))

    def _features(self, X):
        return self.scale * np.cos(X @ self.W.T + self.b)

    def __call__(self, X):
        return self._features(X) @ self.theta * self.y_std + self.y_mean


# ---------------------------------------------------------------------------
# TSEMO
# ---------------------------------------------------------------------------
class TSEMO:
    """
    Parameters
    ----------
    objective : callable, X (n, d) -> Y (n, m). Objectives to MINIMISE.
    lb, ub    : array-like lower / upper bounds of the decision variables.
    n_init    : number of initial Latin-hypercube samples (ignored if X_init given).
    batch_size: number of points proposed and evaluated per iteration.
    kernel    : 'matern52' (default, as in the paper), 'matern32', 'matern12' or 'rbf'.
    n_features: number of random Fourier features for spectral sampling.
    pop_size, n_gen : NSGA-II settings.
    """

    def __init__(self, objective, lb, ub, n_init=None, batch_size=1,
                 kernel="matern52", n_features=500, pop_size=100, n_gen=100,
                 X_init=None, Y_init=None, seed=None, verbose=True):
        self.objective = objective
        self.lb, self.ub = np.asarray(lb, float), np.asarray(ub, float)
        self.d = len(self.lb)
        self.batch_size = batch_size
        self.kernel, self.n_features = kernel, n_features
        self.pop_size, self.n_gen = pop_size, n_gen
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose

        if X_init is None:
            n_init = n_init or 5 * self.d
            sampler = qmc.LatinHypercube(d=self.d, seed=self.rng)
            X_init = self.lb + (self.ub - self.lb) * sampler.random(n_init)
        self.X = np.asarray(X_init, float)
        self.Y = np.asarray(Y_init, float) if Y_init is not None else \
            np.atleast_2d(self.objective(self.X))
        self.m = self.Y.shape[1]
        self.hv_history = []

    # scale inputs to the unit cube for GP fitting
    def _to_unit(self, X):
        return (X - self.lb) / (self.ub - self.lb)

    def _from_unit(self, U):
        return self.lb + U * (self.ub - self.lb)

    def reference_point(self):
        lo, hi = self.Y.min(0), self.Y.max(0)
        return hi + 0.1 * np.maximum(hi - lo, 1e-12)

    def propose(self):
        """One TSEMO step: returns a (batch_size, d) array of new points."""
        U = self._to_unit(self.X)

        # 1-2. GP per objective + spectral sample of each
        samples = [SpectralGPSample(U, self.Y[:, j], self.kernel, self.n_features,
                                    rng=self.rng) for j in range(self.m)]
        sample_f = lambda Uq: np.column_stack([s(Uq) for s in samples])

        # 3. NSGA-II on the sampled functions
        Uc, Fc = nsga2(sample_f, np.zeros(self.d), np.ones(self.d),
                       pop_size=self.pop_size, n_gen=self.n_gen, rng=self.rng)

        # 4. Greedy hypervolume-improvement selection
        ref = self.reference_point()
        front = self.Y[non_dominated_mask(self.Y)]
        chosen = []
        available = np.ones(len(Uc), dtype=bool)
        for _ in range(self.batch_size):
            base_hv = hypervolume(front, ref)
            best_i, best_gain = None, -np.inf
            for i in np.where(available)[0]:
                gain = hypervolume(np.vstack([front, Fc[i]]), ref) - base_hv
                if gain > best_gain:
                    best_i, best_gain = i, gain
            if best_gain <= 0:  # no improvement -> pick a random Pareto candidate
                best_i = self.rng.choice(np.where(available)[0])
            chosen.append(best_i)
            available[best_i] = False
            front = np.vstack([front, Fc[best_i]])
        return self._from_unit(Uc[chosen])

    def run(self, n_iter=20):
        for it in range(n_iter):
            X_new = self.propose()
            Y_new = np.atleast_2d(self.objective(X_new))
            self.X = np.vstack([self.X, X_new])
            self.Y = np.vstack([self.Y, Y_new])
            mask = non_dominated_mask(self.Y)
            self.hv_history.append(hypervolume(self.Y[mask], self.reference_point()))
            if self.verbose:
                print(f"iter {it + 1:3d} | evals {len(self.X):4d} | "
                      f"Pareto points {mask.sum():3d} | HV {self.hv_history[-1]:.5f}")
        return self.pareto_front()

    def pareto_front(self):
        mask = non_dominated_mask(self.Y)
        return self.X[mask], self.Y[mask]
