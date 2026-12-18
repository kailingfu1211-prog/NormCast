"""Checks for the NormCast core. Run: python tests/test_core.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from normcast.datasets import make_synthetic
from normcast.detectors import GraphSAGE, adjacency, bce_with_logits
from normcast.forecaster import DistributionForecaster, haar_two_level, huber_grad
from normcast.metrics import recall_at_fpr
from normcast.normalize import normalize
from normcast.stats import shrink_stats


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


def test_shrink():
    parent = np.array([-1, 0])
    loc = np.zeros((1, 2, 1))
    scale = np.ones((1, 2, 1))
    loc[0, 0, 0] = 10
    loc[0, 1, 0] = 0
    scale[0, 0, 0] = 2
    scale[0, 1, 0] = 4
    cnt = np.array([[100, 50]])
    out_l, out_s = shrink_stats(loc, scale, cnt, parent, kappa=50)
    # lambda = 50/100 = 0.5, child moves halfway to the parent.
    check("shrink location", abs(out_l[0, 1, 0] - 5.0) < 1e-8)
    check("shrink scale", abs(out_s[0, 1, 0] - 3.0) < 1e-8)
    check("shrink root", abs(out_l[0, 0, 0] - 10.0) < 1e-8)


def test_haar_and_huber():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 8, 2))
    lo, hi = haar_two_level(x)
    energy = np.sum(x ** 2)
    coeff = np.sum(lo ** 2) + np.sum(hi ** 2)
    check("haar energy", abs(energy - coeff) / energy < 1e-8)

    pred = rng.normal(size=(6, 2))
    target = rng.normal(size=(6, 2))
    active = np.array([True, True, False, True, True, True])
    loss, grad = huber_grad(pred, target, delta=1.0, active=active)
    eps = 1e-6
    pred[1, 0] += eps
    loss2, _ = huber_grad(pred, target, delta=1.0, active=active)
    pred[1, 0] -= 2 * eps
    loss3, _ = huber_grad(pred, target, delta=1.0, active=active)
    pred[1, 0] += eps
    fd = (loss2 - loss3) / (2 * eps)
    check("huber grad", abs(fd - grad[1, 0]) < 1e-6)
    check("huber inactive", abs(grad[2].sum()) < 1e-12 and loss > 0)


def test_forecaster_grad():
    rng = np.random.default_rng(1)
    model = DistributionForecaster(lookback=4, cal_dim=2, hidden=5, use_frequency=True, seed=1)
    hist = rng.normal(size=(7, 4, 2))
    cal = rng.normal(size=(7, 2))
    target = rng.normal(size=(7, 2))
    active = np.ones(7, dtype=bool)
    pred, cache = model.forward(hist, cal)
    _, g = huber_grad(pred, target, 1.0, active)
    grads = model.backward(cache, g)
    name = model._names.index("W1")
    eps = 1e-6
    orig = model.params["W1"][0, 0]
    model.params["W1"][0, 0] = orig + eps
    pred2, _ = model.forward(hist, cal)
    loss2, _ = huber_grad(pred2, target, 1.0, active)
    model.params["W1"][0, 0] = orig - eps
    pred3, _ = model.forward(hist, cal)
    loss3, _ = huber_grad(pred3, target, 1.0, active)
    model.params["W1"][0, 0] = orig
    fd = (loss2 - loss3) / (2 * eps)
    check("forecaster grad", abs(fd - grads[name][0, 0]) < 1e-5)
    full = DistributionForecaster(lookback=28, cal_dim=2, hidden=64, seed=0)
    print("  parameters at L=28, hidden=64:", full.n_parameters())
    check("forecaster size", 3000 < full.n_parameters() < 9000)


def test_sage_grad():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(6, 3))
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [1, 4], [5, 0]])
    y = np.array([0, 1, 0, 1, 0, -1])
    model = GraphSAGE(3, 4, seed=2, dropout=0.0)
    A = adjacency(edges, 6)
    logit, cache = model.forward(X, A, training=False, rng=None)
    loss, g = bce_with_logits(logit[y >= 0], y[y >= 0], pos_weight=2.0)
    g_full = np.zeros_like(logit)
    g_full[y >= 0] = g
    grads = model.backward(cache, g_full, A)
    eps = 1e-6
    orig = model.params["Ws1"][0, 0]
    model.params["Ws1"][0, 0] = orig + eps
    logit2, _ = model.forward(X, A, training=False, rng=None)
    loss2, _ = bce_with_logits(logit2[y >= 0], y[y >= 0], 2.0)
    model.params["Ws1"][0, 0] = orig - eps
    logit3, _ = model.forward(X, A, training=False, rng=None)
    loss3, _ = bce_with_logits(logit3[y >= 0], y[y >= 0], 2.0)
    model.params["Ws1"][0, 0] = orig
    fd = (loss2 - loss3) / (2 * eps)
    check("graphsage grad", abs(fd - grads[0][0, 0]) < 1e-5)
    check("bce finite", np.isfinite(loss))


def test_recall():
    rng = np.random.default_rng(0)
    y = np.array([0] * 1000 + [1] * 40)
    score = np.concatenate([rng.normal(0, 1, 1000), rng.normal(2, 1, 40)])
    recall = recall_at_fpr(y, score, 0.01)
    check("recall range", 0.0 < recall < 1.0)
    # A score that separates the classes perfectly flags no positive below
    # the top 1% of negatives, and every positive sits above every negative.
    score2 = np.concatenate([np.linspace(0, 1, 1000), np.linspace(2, 3, 40)])
    check("recall perfect", abs(recall_at_fpr(y, score2, 0.01) - 1.0) < 1e-8)


def _run_norm(X, ds, method, epochs, **kw):
    return normalize(
        X, ds.t_index, ds.cohort, ds.parent, ds.window_labels,
        train_t=ds.train_t, adapt_t=list(ds.test_t),
        method=method, lookback=ds.lookback, calendar=ds.calendar,
        seed=0, epochs=epochs, ttu=True, use_surprise=True, **kw,
    )


def test_causality_and_drift():
    ds = make_synthetic()
    out = _run_norm(ds.X, ds, "normcast", epochs=60)
    X2 = ds.X.copy()
    last = int(ds.t_index.max())
    X2[ds.t_index == last] += 10.0
    out2 = _run_norm(X2, ds, "normcast", epochs=60)
    early = ds.t_index < last
    check("causal", np.allclose(out.Z[early], out2.Z[early], atol=1e-8))
    # On a linear drift, forecasting the window median should leave the last
    # test window closer to zero than a single global mean.
    glob = _run_norm(ds.X, ds, "global", epochs=1)
    last_rows = ds.t_index == last
    med_g = abs(np.median(glob.Z[last_rows, 0]))
    med_n = abs(np.median(out.Z[last_rows, 0]))
    print(f"  last-window |median z| global={med_g:.3f} normcast={med_n:.3f}")
    check("drift tracked", med_n < med_g * 0.7)
    check("surprise appended", out.Z.shape[1] == ds.X.shape[1] * 2)
    check("surprise peaks finite", np.isfinite(list(out.surprise_l2.values())).all())


if __name__ == "__main__":
    test_shrink()
    test_haar_and_huber()
    test_forecaster_grad()
    test_sage_grad()
    test_recall()
    test_causality_and_drift()
    print("all tests passed")
