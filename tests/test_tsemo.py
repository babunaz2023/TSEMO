import numpy as np
import pytest

from tsemo import TSEMO, hypervolume, non_dominated_mask, nsga2, zdt1


def test_non_dominated_mask():
    Y = np.array([[1, 2], [2, 1], [2, 2], [0.5, 3]])
    assert non_dominated_mask(Y).tolist() == [True, True, False, True]


def test_hypervolume_2d():
    P = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert hypervolume(P, np.array([3.0, 3.0])) == pytest.approx(3.0)


def test_hypervolume_3d_single_box():
    P = np.array([[0.0, 0.0, 0.0]])
    assert hypervolume(P, np.array([1.0, 2.0, 3.0])) == pytest.approx(6.0)


def test_hypervolume_3d_matches_monte_carlo():
    rng = np.random.default_rng(0)
    P = rng.random((8, 3))
    ref = np.ones(3) * 1.1
    S = rng.random((200_000, 3)) * ref
    dominated = np.zeros(len(S), dtype=bool)
    for p in P:
        dominated |= np.all(S >= p, axis=1)
    mc = dominated.mean() * np.prod(ref)
    assert hypervolume(P, ref) == pytest.approx(mc, rel=0.02)


def test_nsga2_finds_zdt1_front():
    X, F = nsga2(zdt1, np.zeros(3), np.ones(3), pop_size=60, n_gen=150, rng=0)
    err = np.abs(F[:, 1] - (1 - np.sqrt(F[:, 0])))
    assert np.median(err) < 0.05


def test_tsemo_runs_and_improves():
    opt = TSEMO(zdt1, lb=np.zeros(2), ub=np.ones(2), n_init=8, batch_size=2,
                pop_size=40, n_gen=30, n_features=200, seed=1, verbose=False)
    Xp, Yp = opt.run(n_iter=4)
    assert opt.X.shape == (16, 2) and opt.Y.shape == (16, 2)
    assert np.all((opt.X >= 0) & (opt.X <= 1))
    assert len(Yp) >= 1
    assert opt.hv_history[-1] >= opt.hv_history[0] - 1e-9
