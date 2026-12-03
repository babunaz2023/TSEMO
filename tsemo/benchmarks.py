"""Standard multi-objective test problems (all objectives minimised)."""

import numpy as np


def zdt1(X):
    """ZDT1, x in [0, 1]^d. Convex Pareto front f2 = 1 - sqrt(f1)."""
    X = np.atleast_2d(X)
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    f2 = g * (1 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2])


def zdt2(X):
    """ZDT2, x in [0, 1]^d. Non-convex Pareto front f2 = 1 - f1^2."""
    X = np.atleast_2d(X)
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    f2 = g * (1 - (f1 / g) ** 2)
    return np.column_stack([f1, f2])


def vlmop2(X):
    """VLMOP2, x in [-2, 2]^d. Smooth, non-convex 2-objective problem."""
    X = np.atleast_2d(X)
    d = X.shape[1]
    c = 1 / np.sqrt(d)
    f1 = 1 - np.exp(-np.sum((X - c) ** 2, axis=1))
    f2 = 1 - np.exp(-np.sum((X + c) ** 2, axis=1))
    return np.column_stack([f1, f2])
