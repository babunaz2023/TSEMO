# TSEMO-Python

**Thompson Sampling Efficient Multi-objective Optimization (TSEMO)** in pure Python.

TSEMO is a Bayesian optimization algorithm for **expensive black-box problems with several conflicting objectives**: simulations, lab experiments, process design, hyperparameter tuning, and similar. It finds a good approximation of the **Pareto front** in a small number of function evaluations (often tens rather than thousands).

This is an independent, lightweight implementation of the algorithm proposed by
Bradford, Schweidtmann & Lapkin (2018). It depends only on `numpy`, `scipy`, and `scikit-learn`.

<p align="center">
  <img src="docs/tsemo_zdt1.png" width="520" alt="TSEMO on ZDT1">
</p>
<p align="center"><em>TSEMO on the ZDT1 benchmark (4 variables). It recovers the true Pareto front with 60 evaluations.</em></p>

---

## How it works

Each iteration of TSEMO does the following:

1. **Gaussian process surrogates.** It fits one GP per objective to all data collected so far. The kernel is Matérn 5/2 by default, with a separate length scale per input (ARD), and the hyperparameters are fitted by maximum likelihood.
2. **Thompson sampling via spectral sampling.** It draws one random function from each GP posterior using *random Fourier features*. Each sample is an explicit, cheap function that can be evaluated anywhere.
3. **NSGA-II on the samples.** It runs a genetic algorithm (NSGA-II) on the sampled functions to find their Pareto set. This is cheap because no real evaluations happen here.
4. **Hypervolume-improvement selection.** From that candidate set, it greedily picks the point(s) that most increase the **hypervolume** of the current observed Pareto front.
5. **Evaluate & repeat.** It evaluates the real objective at the chosen point(s), adds the result to the data, and goes back to step 1.

Thompson sampling gives a natural balance between exploration and exploitation, and selecting by hypervolume pushes the front both outward and towards an even spread. With `batch_size > 1` the algorithm proposes several points per iteration, which is useful for running experiments in parallel.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/tsemo-python.git
cd tsemo-python
pip install -e .            # core
pip install -e ".[dev]"     # + pytest and matplotlib
```

Or just install the requirements and import the `tsemo/` folder directly:

```bash
pip install -r requirements.txt
```

## Quick start

```python
import numpy as np
from tsemo import TSEMO

def objectives(X):
    """X: (n, d) array -> (n, m) array of objectives to MINIMISE."""
    f1 = X[:, 0]
    f2 = (1 + X[:, 1]) / X[:, 0]
    return np.column_stack([f1, f2])

opt = TSEMO(objectives, lb=[0.1, 0.0], ub=[1.0, 5.0],
            n_init=10, batch_size=1, seed=0)

X_pareto, Y_pareto = opt.run(n_iter=30)
print(Y_pareto)
```

> **Maximising?** Return the negative of that objective.

### Existing data

If you already have measurements, start from them instead of a Latin hypercube design:

```python
opt = TSEMO(objectives, lb, ub, X_init=X_old, Y_init=Y_old)
```

### Step-by-step / human-in-the-loop use

For lab experiments where you evaluate the objectives yourself, call `propose()` to get the next points, run your experiments, and append the results:

```python
X_next = opt.propose()          # (batch_size, d) suggested experiments
Y_next = run_my_experiments(X_next)
opt.X = np.vstack([opt.X, X_next])
opt.Y = np.vstack([opt.Y, Y_next])
```

## API

### `TSEMO(objective, lb, ub, **options)`

| Argument | Default | Description |
|---|---|---|
| `objective` | — | Callable `X (n, d) -> Y (n, m)`; all objectives are minimised |
| `lb`, `ub` | — | Lower / upper bounds of the decision variables |
| `n_init` | `5 * d` | Number of initial Latin-hypercube samples |
| `batch_size` | `1` | Points proposed and evaluated per iteration |
| `kernel` | `"matern52"` | `"matern52"`, `"matern32"`, `"matern12"` or `"rbf"` |
| `n_features` | `500` | Random Fourier features used for spectral sampling |
| `pop_size`, `n_gen` | `100`, `100` | NSGA-II population size and generations |
| `X_init`, `Y_init` | `None` | Optional existing data |
| `seed` | `None` | Random seed for reproducibility |
| `verbose` | `True` | Print progress after each iteration |

| Method / attribute | Description |
|---|---|
| `run(n_iter)` | Runs `n_iter` iterations and returns `(X_pareto, Y_pareto)` |
| `propose()` | Runs one TSEMO step and returns the next batch of points (without evaluating them) |
| `pareto_front()` | Current non-dominated `(X, Y)` |
| `X`, `Y` | All evaluated inputs and objectives |
| `hv_history` | Hypervolume after each iteration |

### Utilities

- `hypervolume(P, ref)`: exact hypervolume. It uses a sweep line for 2 objectives and recursive slicing for 3 or more.
- `non_dominated_mask(Y)`: boolean mask of the Pareto-optimal rows.
- `nsga2(func, lb, ub, pop_size, n_gen)`: a standalone NSGA-II (SBX crossover + polynomial mutation).
- `SpectralGPSample(X, y, kernel, n_features)`: fits a GP and draws a spectral posterior sample.
- Benchmarks: `zdt1`, `zdt2`, `vlmop2`.

## Examples

```bash
python examples/zdt1_example.py      # benchmark + plot
python examples/custom_problem.py    # template for your own problem (batch mode)
```

Example output on ZDT1. The values found match the analytical front f₂ = 1 − √f₁:

```
  f1      f2       true f2
  0.0473  0.7826   0.7826
  0.2442  0.5058   0.5058
  0.5398  0.2653   0.2653
  0.7872  0.1128   0.1127
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q
```

## Performance notes

- Most of the runtime goes on NSGA-II and refitting the GPs each iteration. For faster runs, reduce `pop_size`, `n_gen` or `n_features`.
- Exact hypervolume becomes expensive for many objectives (≥ 5) combined with large fronts.
- GPs scale as O(n³) in the number of evaluations, which is fine for the few-hundred-evaluation budgets TSEMO is designed for.

## Project structure

```
tsemo-python/
├── tsemo/
│   ├── __init__.py
│   ├── core.py          # TSEMO, GP spectral sampling, NSGA-II, hypervolume
│   └── benchmarks.py    # ZDT1, ZDT2, VLMOP2
├── examples/
│   ├── zdt1_example.py
│   └── custom_problem.py
├── tests/
│   └── test_tsemo.py
├── docs/tsemo_zdt1.png
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Reference

If you use this code in academic work, please cite the original TSEMO paper:

> E. Bradford, A. M. Schweidtmann, A. Lapkin.
> *Efficient multiobjective optimization employing Gaussian processes, spectral sampling and a genetic algorithm.*
> Journal of Global Optimization, 71(2), 407–438, 2018. https://doi.org/10.1007/s10898-018-0609-2

```bibtex
@article{bradford2018tsemo,
  title   = {Efficient multiobjective optimization employing Gaussian processes,
             spectral sampling and a genetic algorithm},
  author  = {Bradford, Eric and Schweidtmann, Artur M. and Lapkin, Alexei},
  journal = {Journal of Global Optimization},
  volume  = {71},
  number  = {2},
  pages   = {407--438},
  year    = {2018},
  doi     = {10.1007/s10898-018-0609-2}
}
```

## License

MIT. See [LICENSE](LICENSE).
