"""Template: optimise your own expensive black-box function with TSEMO.

Replace `my_objectives` with your simulation / experiment.
"""

import numpy as np
from tsemo import TSEMO


def my_objectives(X):
    """X: (n, d) array of inputs -> (n, m) array of objectives to MINIMISE.
    To maximise a quantity, return its negative."""
    X = np.atleast_2d(X)
    temperature, residence_time = X[:, 0], X[:, 1]
    cost = 0.02 * temperature + 0.5 * residence_time
    yield_ = 1 - np.exp(-0.01 * temperature * residence_time)
    return np.column_stack([cost, -yield_])          # minimise cost, maximise yield


if __name__ == "__main__":
    opt = TSEMO(
        my_objectives,
        lb=[30.0, 0.5],       # lower bounds: temperature, residence time
        ub=[120.0, 10.0],     # upper bounds
        n_init=10,
        batch_size=2,         # propose 2 experiments per iteration
        seed=42,
    )
    X_pf, Y_pf = opt.run(n_iter=10)
    print("\nPareto-optimal inputs:\n", X_pf)
    print("Pareto-optimal objectives:\n", Y_pf)
