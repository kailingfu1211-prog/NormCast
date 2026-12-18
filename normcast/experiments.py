"""Run the controlled normalization comparison.

Hyperparameters of each detector are chosen on the validation windows under
global normalization, then frozen. Every other row changes only the
normalization of the same detector.
"""

import argparse
import json
import os
import time

import numpy as np

from .common import FORECAST_EPOCHS
from .datasets import describe, load_dgraph, load_elliptic, load_ieee, make_synthetic
from .detectors import (
    induced_edges,
    predict_graphsage,
    predict_xgb,
    slice_graph,
    train_graphsage,
    train_xgb,
)
from .metrics import auprc, paired_bootstrap_auprc, recall_at_fpr
from .normalize import normalize
from .stats import MAD_SCALE, variable_columns


PAPER = {
    ("elliptic", "xgb", "random"): (96.3, 93.8),
    ("elliptic", "xgb", "global"): (72.4, 69.1),
    ("elliptic", "xgb", "inwindow"): (75.9, 72.6),
    ("elliptic", "xgb", "prev"): (74.3, 70.8),
    ("elliptic", "xgb", "ema"): (73.8, 70.5),
    ("elliptic", "xgb", "normcast_nottu"): (76.8, 73.4),
    ("elliptic", "xgb", "normcast"): (78.1, 74.9),
    ("elliptic", "sage", "random"): (89.7, 81.2),
    ("elliptic", "sage", "global"): (58.6, 47.3),
    ("elliptic", "sage", "inwindow"): (64.9, 54.1),
    ("elliptic", "sage", "prev"): (62.7, 51.6),
    ("elliptic", "sage", "ema"): (61.9, 50.8),
    ("elliptic", "sage", "normcast_nottu"): (66.2, 55.7),
    ("elliptic", "sage", "normcast"): (67.5, 57.0),
}

METHODS = [
    ("global", dict(method="global")),
    ("inwindow", dict(method="inwindow")),
    ("prev", dict(method="prev")),
    ("ema", dict(method="ema")),
    ("normcast_nottu", dict(method="normcast", ttu=False, use_surprise=True)),
    ("normcast", dict(method="normcast", ttu=True, use_surprise=True)),
]


def _rows(ds, times):
    return np.flatnonzero(np.isin(ds.t_index, times))


def _labeled(idx, y):
    idx = np.asarray(idx)
    return idx[y[idx] >= 0]


def _metrics(y, score):
    return {
        "auprc": auprc(y, score) * 100.0,
        "recall_at_1fpr": recall_at_fpr(y, score, 0.01) * 100.0,
        "n": int(len(y)),
        "n_fraud": int(np.sum(y == 1)),
    }


def _pos_weight(y):
    y = y[y >= 0]
    return float(max(np.sum(y == 0), 1) / max(np.sum(y == 1), 1))


def _apply_norm(ds, X, method_kwargs, train_t, adapt_t, seed, epochs, X_stats=None):
    kw = dict(
        method="global", ttu=True, use_frequency=True, use_scale=True,
        use_surprise=False, stat="robust",
    )
    kw.update(method_kwargs)
    return normalize(
        X, ds.t_index, ds.cohort, ds.parent, ds.window_labels,
        train_t=train_t, adapt_t=adapt_t, lookback=ds.lookback,
        calendar=ds.calendar, seed=seed, epochs=epochs,
        X_stats=X_stats, **kw,
    )


def _adapt_times(ds, train_t):
    train_set = set(int(t) for t in train_t)
    last = int(np.max(ds.test_t))
    return [t for t in range(last + 1) if t not in train_set]


def _fit_xgb(Z, y, train_idx, params, seed, val_idx=None):
    Xtr, ytr = Z[train_idx], y[train_idx]
    if val_idx is not None and len(val_idx):
        return train_xgb(Xtr, ytr, params, seed, Z[val_idx], y[val_idx])
    return train_xgb(Xtr, ytr, params, seed)


def _fit_sage(ds, Z, train_t, params, seed, val_t=None, groupdro=False):
    nodes, edges = slice_graph(ds, train_t)
    X = Z[nodes]
    y = ds.y[nodes]
    t_local = ds.t_index[nodes]
    val_fn = None
    if val_t is not None and len(val_t):
        vnodes, vedges = slice_graph(ds, val_t)
        def val_fn(model, vnodes=vnodes, vedges=vedges):
            score = predict_graphsage(model, Z[vnodes], vedges)
            mask = ds.y[vnodes] >= 0
            if mask.sum() == 0 or ds.y[vnodes][mask].min() == ds.y[vnodes][mask].max():
                return float("nan")
            return auprc(ds.y[vnodes][mask], score[mask])
    model = train_graphsage(
        X, y, edges, t_local,
        epochs=int(params["epochs"]), lr=float(params["lr"]),
        hidden=int(params["hidden"]), dropout=float(params["dropout"]),
        seed=seed, pos_weight=float(params["pos_weight"]),
        groupdro=groupdro, val_fn=val_fn, patience=int(params.get("patience", 8)),
    )
    return model


def tune_xgb(ds, Z, y, quick):
    train_idx = _labeled(_rows(ds, ds.tune_train_t), y)
    val_idx = _labeled(_rows(ds, ds.val_t), y)
    balanced = _pos_weight(y[train_idx])
    if quick:
        grid = [dict(max_depth=4, learning_rate=0.1, scale_pos_weight=balanced)]
        cap, patience = 40, 10
    else:
        grid = []
        for depth in (4, 6, 8):
            for lr in (0.05, 0.1):
                for spw in (1.0, balanced):
                    grid.append(dict(max_depth=depth, learning_rate=lr, scale_pos_weight=spw))
        cap, patience = 400, 30
    best = None
    for spec in grid:
        params = dict(
            n_estimators=cap, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=1.0, reg_lambda=1.0, n_jobs=8,
            early_stopping_rounds=patience, **spec,
        )
        model = _fit_xgb(Z, y, train_idx, params, seed=0, val_idx=val_idx)
        score = predict_xgb(model, Z[val_idx])
        metric = auprc(y[val_idx], score)
        rounds = int(getattr(model, "best_iteration", cap - 1)) + 1
        cand = dict(spec)
        cand.update(n_estimators=rounds, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=1.0, reg_lambda=1.0, n_jobs=8, val_auprc=metric)
        print(f"  xgb tune depth={spec['max_depth']} lr={spec['learning_rate']} "
              f"spw={spec['scale_pos_weight']:.2f} rounds={rounds} val_auprc={metric*100:.2f}")
        if best is None or metric > best["val_auprc"]:
            best = cand
    best.pop("early_stopping_rounds", None)
    return best


def tune_sage(ds, Z, quick):
    pw = _pos_weight(ds.y[_rows(ds, ds.tune_train_t)])
    if quick:
        grid = [dict(lr=1e-3, dropout=0.3, hidden=32, epochs=5, patience=5)]
    else:
        grid = []
        for lr in (1e-3, 3e-3):
            for dropout in (0.3, 0.5):
                grid.append(dict(lr=lr, dropout=dropout, hidden=128, epochs=30, patience=8))
    best = None
    for spec in grid:
        params = dict(spec)
        params["pos_weight"] = pw
        model = _fit_sage(ds, Z, ds.tune_train_t, params, seed=0, val_t=ds.val_t)
        print(f"  sage tune lr={spec['lr']} dropout={spec['dropout']} "
              f"hidden={spec['hidden']} best_epoch={model.best_epoch}")
        # The validation score of the restored best epoch is what train_graphsage selected.
        vnodes, vedges = slice_graph(ds, ds.val_t)
        score = predict_graphsage(model, Z[vnodes], vedges)
        mask = ds.y[vnodes] >= 0
        metric = auprc(ds.y[vnodes][mask], score[mask])
        cand = dict(spec)
        cand["epochs"] = int(model.best_epoch)
        cand["pos_weight"] = pw
        cand["val_auprc"] = metric
        print(f"    val_auprc={metric*100:.2f} epochs={cand['epochs']}")
        if best is None or metric > best["val_auprc"]:
            best = cand
    return best


def _sage_nodes_edges(ds, times, include_history):
    """GraphSAGE subgraph.

    On Elliptic every edge stays inside its window, so the nodes in `times`
    are enough. On DGraph-Fin a node may connect to an earlier window, and
    those earlier nodes have to be in the scored graph or the two-hop
    neighborhood is cut off. They are not used as prediction targets.
    """
    causal = ds.edge_t.size > 0 and bool(np.any(ds.edge_t >= 0))
    if include_history and causal:
        tmax = int(np.max(list(times)))
        nodes = np.flatnonzero((ds.t_index >= 0) & (ds.t_index <= tmax))
        from .detectors import causal_induced_edges
        edges = causal_induced_edges(ds.edges, ds.edge_t, ds.t_index, nodes, len(ds.y))
        return nodes, edges
    return slice_graph(ds, times)


def _eval_split(kind, model, ds, Z, times):
    if kind == "sage":
        nodes, edges = _sage_nodes_edges(ds, times, include_history=True)
        score_all = predict_graphsage(model, Z[nodes], edges)
        target = np.isin(ds.t_index[nodes], list(times)) & (ds.y[nodes] >= 0)
        y = ds.y[nodes][target]
        score = score_all[target]
        t_of = ds.t_index[nodes][target]
    else:
        idx = _labeled(_rows(ds, times), ds.y)
        score = predict_xgb(model, Z[idx])
        y = ds.y[idx]
        t_of = ds.t_index[idx]
    metrics = _metrics(y, score)
    by_window = []
    for t in times:
        mask = t_of == t
        if mask.sum() == 0 or y[mask].min() == y[mask].max():
            by_window.append({"window": int(ds.window_labels[t]), "auprc": None})
            continue
        by_window.append({
            "window": int(ds.window_labels[t]),
            "auprc": auprc(y[mask], score[mask]),
        })
    return metrics, by_window, t_of, score


def run_methods(ds, X, hparams, seeds, epochs, methods, quick_sage_epochs=None):
    records = []
    curves = {name: [] for name, _ in methods}
    surprises = []
    adapt_t = _adapt_times(ds, ds.train_t)
    train_idx = _labeled(_rows(ds, ds.train_t), ds.y)
    for seed in seeds:
        for name, kw in methods:
            t0 = time.time()
            out = _apply_norm(ds, X, kw, ds.train_t, adapt_t, seed, epochs)
            Z = out.Z
            if name.startswith("normcast") and seed == seeds[0]:
                surprises.append((name, out.surprise_l2, out.n_parameters))
            if "xgb" in hparams:
                model = _fit_xgb(Z, ds.y, train_idx, hparams["xgb"], seed)
                metrics, by_window, idx, score = _eval_split("xgb", model, ds, Z, ds.test_t)
                rec = dict(detector="xgb", method=name, seed=int(seed), seconds=time.time() - t0,
                           n_parameters=out.n_parameters, **metrics)
                records.append(rec)
                curves[name].append(by_window)
                print(f"xgb {name} seed={seed} AUPRC={metrics['auprc']:.2f} "
                      f"R@1%={metrics['recall_at_1fpr']:.2f} ({rec['seconds']:.1f}s)")
            if "sage" in hparams:
                params = dict(hparams["sage"])
                if quick_sage_epochs:
                    params["epochs"] = quick_sage_epochs
                model = _fit_sage(ds, Z, ds.train_t, params, seed)
                metrics, by_window, _, _ = _eval_split("sage", model, ds, Z, ds.test_t)
                rec = dict(detector="sage", method=name, seed=int(seed), seconds=time.time() - t0,
                           n_parameters=out.n_parameters, **metrics)
                records.append(rec)
                print(f"sage {name} seed={seed} AUPRC={metrics['auprc']:.2f} "
                      f"R@1%={metrics['recall_at_1fpr']:.2f} ({rec['seconds']:.1f}s)")
    return records, curves, surprises


def run_random_reference(ds, X, hparams, seeds):
    """Same number of observations as the temporal split, drawn once and then fixed."""
    rng = np.random.default_rng(0)
    n_train = int(np.isin(ds.t_index, ds.train_t).sum())
    n_test = int(np.isin(ds.t_index, ds.test_t).sum())
    eligible = np.flatnonzero(ds.t_index >= 0)
    perm = rng.permutation(eligible)
    test_rows = perm[:n_test]
    train_rows = perm[n_test:n_test + n_train]
    from .normalize import global_from_rows
    Z = global_from_rows(X, train_rows)
    records = []
    tr = _labeled(train_rows, ds.y)
    te = _labeled(test_rows, ds.y)
    for seed in seeds:
        if "xgb" in hparams:
            model = _fit_xgb(Z, ds.y, tr, hparams["xgb"], seed)
            score = predict_xgb(model, Z[te])
            metrics = _metrics(ds.y[te], score)
            records.append(dict(detector="xgb", method="random", seed=int(seed), **metrics))
            print(f"xgb random seed={seed} AUPRC={metrics['auprc']:.2f}")
        if "sage" in hparams:
            edges = induced_edges(ds.edges, train_rows, len(ds.y))
            local_t = np.zeros(len(train_rows), dtype=np.int64)
            params = hparams["sage"]
            model = train_graphsage(
                Z[train_rows], ds.y[train_rows], edges, local_t,
                epochs=int(params["epochs"]), lr=float(params["lr"]),
                hidden=int(params["hidden"]), dropout=float(params["dropout"]),
                seed=seed, pos_weight=float(params["pos_weight"]),
            )
            te_edges = induced_edges(ds.edges, test_rows, len(ds.y))
            score_all = predict_graphsage(model, Z[test_rows], te_edges)
            mask = ds.y[test_rows] >= 0
            metrics = _metrics(ds.y[test_rows][mask], score_all[mask])
            records.append(dict(detector="sage", method="random", seed=int(seed), **metrics))
            print(f"sage random seed={seed} AUPRC={metrics['auprc']:.2f}")
    return records


def run_ablation(ds, X, hparams, seeds, epochs):
    if "xgb" not in hparams:
        return []
    variants = [
        ("normcast", dict(method="normcast", ttu=True, use_surprise=True, use_frequency=True, use_scale=True, stat="robust")),
        ("w/o TTU", dict(method="normcast", ttu=False, use_surprise=True)),
        ("w/o frequency", dict(method="normcast", ttu=True, use_surprise=True, use_frequency=False)),
        ("w/o scale", dict(method="normcast", ttu=True, use_surprise=True, use_scale=False)),
        ("w/o surprise", dict(method="normcast", ttu=True, use_surprise=False)),
        ("mean/std", dict(method="normcast", ttu=True, use_surprise=True, stat="mean")),
    ]
    if len(ds.parent) > 1:
        variants.append(("population cohort", "population"))
    records = []
    adapt_t = _adapt_times(ds, ds.train_t)
    train_idx = _labeled(_rows(ds, ds.train_t), ds.y)
    saved = (ds.cohort.copy(), ds.parent.copy())
    for name, kw in variants:
        if kw == "population":
            ds.cohort = np.zeros(len(ds.y), dtype=np.int64)
            ds.parent = np.array([-1], dtype=np.int64)
            kw = dict(method="normcast", ttu=True, use_surprise=True)
        block = []
        for seed in seeds:
            out = _apply_norm(ds, X, kw, ds.train_t, adapt_t, seed, epochs)
            model = _fit_xgb(out.Z, ds.y, train_idx, hparams["xgb"], seed)
            metrics, _, _, _ = _eval_split("xgb", model, ds, out.Z, ds.test_t)
            block.append(metrics)
            print(f"ablation {name} seed={seed} AUPRC={metrics['auprc']:.2f}")
        ds.cohort, ds.parent = saved
        records.append({"variant": name, "detector": "xgb", "runs": block})
    return records


def _contaminate(X, y, t_index, train_t, test_t, frac, seed):
    rng = np.random.default_rng(seed)
    out = np.array(X, copy=True)
    train_rows = np.isin(t_index, train_t)
    fraud = np.flatnonzero(train_rows & (y == 1))
    if len(fraud) == 0 or frac <= 0:
        return out
    med = np.median(X[train_rows], axis=0)
    dist = np.linalg.norm(X[fraud] - med, axis=1)
    k = max(1, int(round(0.01 * len(fraud))))
    extreme = fraud[np.argpartition(dist, -k)[-k:]]
    for t in test_t:
        idx = np.flatnonzero(t_index == t)
        n_rep = int(round(frac * len(idx)))
        if n_rep <= 0:
            continue
        choose = rng.choice(idx, n_rep, replace=False)
        copies = X[rng.choice(extreme, n_rep, replace=True)]
        out[choose] = copies
    return out


def run_bursts(ds, X, hparams, epochs, seed=0):
    """Inject extreme training fraud into test-window statistics only."""
    if "xgb" not in hparams:
        return []
    fracs = [0.0, 0.01, 0.02, 0.05, 0.10]
    variants = {
        "median/MAD": dict(method="normcast", ttu=True, use_surprise=True, stat="robust"),
        "mean/std": dict(method="normcast", ttu=True, use_surprise=True, stat="mean"),
        "global": dict(method="global"),
    }
    adapt_t = _adapt_times(ds, ds.train_t)
    train_idx = _labeled(_rows(ds, ds.train_t), ds.y)
    rows = []
    for vname, kw in variants.items():
        clean = _apply_norm(ds, X, kw, ds.train_t, adapt_t, seed, epochs)
        model = _fit_xgb(clean.Z, ds.y, train_idx, hparams["xgb"], seed)
        for frac in fracs:
            X_stats = _contaminate(X, ds.y, ds.t_index, ds.train_t, ds.test_t, frac, seed=1)
            out = _apply_norm(ds, X, kw, ds.train_t, adapt_t, seed, epochs, X_stats=X_stats)
            metrics, _, _, _ = _eval_split("xgb", model, ds, out.Z, ds.test_t)
            rows.append({"variant": vname, "burst": frac, **metrics})
            print(f"burst {vname} {frac:.0%} AUPRC={metrics['auprc']:.2f}")
    return rows


def run_retrain(ds, X, hparams, epochs, seed=0):
    """Periodic XGBoost retraining with a label delay. The initial model uses the training windows."""
    if "xgb" not in hparams:
        return []
    kw = dict(method="normcast", ttu=True, use_surprise=True)
    adapt_t = _adapt_times(ds, ds.train_t)
    norm = _apply_norm(ds, X, kw, ds.train_t, adapt_t, seed, epochs).Z
    glob = _apply_norm(ds, X, dict(method="global"), ds.train_t, adapt_t, seed, epochs).Z
    delays_weeks = [0, 2, 4, 8, 12]
    period_steps = max(1, int(round(4.0 / ds.weeks_per_step)))
    results = []
    for weeks in delays_weeks:
        delay_steps = 0 if weeks == 0 else max(1, int(round(weeks / ds.weeks_per_step)))
        for tag, Z in (("retrain", glob), ("ours+retrain", norm), ("ours", norm)):
            if tag == "ours":
                model = _fit_xgb(Z, ds.y, _labeled(_rows(ds, ds.train_t), ds.y), hparams["xgb"], seed)
                metrics, _, _, _ = _eval_split("xgb", model, ds, Z, ds.test_t)
                results.append({"delay_weeks": weeks, "method": tag, **metrics})
                continue
            scores = np.full(len(ds.y), np.nan)
            model = _fit_xgb(Z, ds.y, _labeled(_rows(ds, ds.train_t), ds.y), hparams["xgb"], seed)
            train_labels = set(int(ds.window_labels[t]) for t in ds.train_t)
            for i, t in enumerate(ds.test_t):
                label = int(ds.window_labels[t])
                if i > 0 and i % period_steps == 0:
                    cutoff = label - 1 if delay_steps == 0 else label - delay_steps
                    ok = np.zeros(len(ds.y), dtype=bool)
                    for u in range(len(ds.window_labels)):
                        lab = int(ds.window_labels[u])
                        if lab in train_labels or lab <= cutoff:
                            ok[ds.t_index == u] = True
                    idx = _labeled(np.flatnonzero(ok), ds.y)
                    model = _fit_xgb(Z, ds.y, idx, hparams["xgb"], seed)
                rows = _labeled(_rows(ds, [t]), ds.y)
                scores[rows] = predict_xgb(model, Z[rows])
            te = _labeled(_rows(ds, ds.test_t), ds.y)
            metrics = _metrics(ds.y[te], scores[te])
            results.append({"delay_weeks": weeks, "method": tag, **metrics})
            print(f"retrain delay={weeks}w {tag} AUPRC={metrics['auprc']:.2f}")
    return results


def class_forecast_error(ds, X, epochs, n_sub=3):
    """Fig. 3(b): one-step error of class-conditional window statistics.

    The normal class is subsampled to the fraud count in each window so the
    sampling noise matches. Error is RMSE on test windows divided by the
    standard deviation of that statistic across windows.
    """
    from .forecaster import DistributionForecaster
    from .stats import fill_remaining, forward_fill_time, safe_scale, zscore_fit

    n_t = len(ds.window_labels)
    d = X.shape[1]
    fraud_n = np.array([np.sum((ds.t_index == t) & (ds.y == 1)) for t in range(n_t)])
    ratios = {"normal": [], "fraud": []}
    for sub in range(n_sub):
        rng = np.random.default_rng(100 + sub)
        for cls, name in ((0, "normal"), (1, "fraud")):
            loc = np.full((n_t, d), np.nan)
            scale = np.full((n_t, d), np.nan)
            for t in range(n_t):
                rows = X[(ds.t_index == t) & (ds.y == cls)]
                cap = int(fraud_n[t])
                if name == "normal" and cap > 0 and len(rows) > cap:
                    rows = rows[rng.choice(len(rows), cap, replace=False)]
                if len(rows) == 0:
                    continue
                med = np.median(rows, axis=0)
                loc[t] = med
                scale[t] = MAD_SCALE * np.median(np.abs(rows - med), axis=0)
            err = _series_forecast_error(loc, scale, ds, epochs, seed=sub)
            if err is not None:
                ratios[name].append(err)
    out = {}
    for name, vals in ratios.items():
        out[name] = float(np.mean(vals)) if vals else float("nan")
    if out["normal"] and out["fraud"] and out["normal"] > 0:
        out["fraud_over_normal"] = out["fraud"] / out["normal"]
    return out


def _series_forecast_error(loc, scale, ds, epochs, seed):
    from .forecaster import DistributionForecaster
    from .normalize import _batch_at, _collect
    from .stats import fill_remaining, forward_fill_time, safe_scale, zscore_fit

    observed = np.isfinite(loc).any(axis=1)
    loc = loc[:, None, :]
    scale = scale[:, None, :]
    train_t = [int(t) for t in ds.train_t]
    loc = fill_remaining(forward_fill_time(loc), train_t)
    scale = safe_scale(fill_remaining(forward_fill_time(scale), train_t))
    log_s = np.log(scale + 1e-6)
    mu_m, sig_m, act_m = zscore_fit(loc, train_t)
    mu_s, sig_s, act_s = zscore_fit(log_s, train_t)
    active = act_m & act_s
    if int(active.sum()) == 0:
        return None
    m_z = np.clip((loc - mu_m) / sig_m, -30, 30)
    s_z = np.clip((log_s - mu_s) / sig_s, -30, 30)
    model = DistributionForecaster(ds.lookback, 2, use_frequency=True, seed=seed)
    packed = _collect(m_z, s_z, train_t, ds.window_labels, ds.lookback, ds.calendar)
    if packed is None:
        return None
    hist, cal, target, used = packed
    act = np.tile(active.reshape(-1), len(used))
    model.fit(hist, cal, target, act, epochs=epochs)
    # Predict test windows and score in standardized units, then convert the
    # Compare original-unit RMSE with the standard deviation of each series.
    # Windows that had no labeled rows of this class stay out of the score.
    preds_m = np.full_like(loc[:, 0, :], np.nan)
    preds_s = np.full_like(scale[:, 0, :], np.nan)
    for t in ds.test_t:
        t = int(t)
        if t < ds.lookback:
            continue
        hist, cal, _ = _batch_at(m_z, s_z, t, ds.window_labels[t], ds.lookback, ds.calendar)
        pred, _ = model.forward(hist, cal)
        pred = pred.reshape(loc.shape[1], loc.shape[2], 2)
        preds_m[t] = pred[0, :, 0] * sig_m[0] + mu_m[0]
        preds_s[t] = np.exp(np.clip(pred[0, :, 1] * sig_s[0] + mu_s[0], -20, 20))
    true = np.concatenate([loc[:, 0, :], log_s[:, 0, :]], axis=1)
    pred_cat = np.concatenate([preds_m, np.log(np.maximum(preds_s, 1e-6))], axis=1)
    true[~observed] = np.nan
    pred_cat[~observed] = np.nan
    return _macro_rmse(true, pred_cat, ds.test_t)


def _macro_rmse(true, pred, test_t):
    ratios = []
    test_t = [int(t) for t in test_t]
    for d in range(true.shape[1]):
        series = true[:, d]
        std = np.nanstd(series)
        if not np.isfinite(std) or std < 1e-8:
            continue
        err = pred[test_t, d] - true[test_t, d]
        err = err[np.isfinite(err)]
        if len(err) == 0:
            continue
        ratios.append(np.sqrt(np.mean(err ** 2)) / std)
    if not ratios:
        return None
    return float(np.mean(ratios))


def _aggregate(records):
    groups = {}
    for rec in records:
        key = (rec["detector"], rec["method"])
        groups.setdefault(key, []).append(rec)
    rows = []
    for (det, method), items in groups.items():
        a = np.array([r["auprc"] for r in items], dtype=np.float64)
        b = np.array([r["recall_at_1fpr"] for r in items], dtype=np.float64)
        rows.append({
            "detector": det, "method": method,
            "auprc_mean": float(np.mean(a)), "auprc_std": float(np.std(a)),
            "recall_mean": float(np.mean(b)), "recall_std": float(np.std(b)),
            "n_seeds": len(items),
        })
    return rows


def _plot(path, ds, curves, surprise):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Average per-window AUPRC across seeds for XGBoost curves of three methods.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for name, style in (("global", "-"), ("inwindow", "--"), ("normcast", "-")):
        seqs = curves.get(name) or []
        if not seqs:
            continue
        labels = [p["window"] for p in seqs[0]]
        mat = []
        for seq in seqs:
            mat.append([np.nan if p["auprc"] is None else p["auprc"] for p in seq])
        mean = np.nanmean(np.asarray(mat, dtype=np.float64), axis=0)
        axes[0].plot(labels, mean, style, label=name)
    axes[0].set_xlabel(f"{ds.name} window")
    axes[0].set_ylabel("AUPRC")
    axes[0].legend(frameon=False)
    if surprise:
        labs = sorted(surprise)
        axes[1].plot(labs, [surprise[k] for k in labs])
        axes[1].set_xlabel(f"{ds.name} window")
        axes[1].set_ylabel("surprise ||r||")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _write_summary(path, ds, rows, extra):
    lines = [f"# {ds.name}", "", "| detector | method | AUPRC | R@1%FPR | paper AUPRC | paper R@1% |", "|---|---|---|---|---|---|"]
    for row in rows:
        key = (ds.name, row["detector"], row["method"])
        paper = PAPER.get(key)
        paper_s = "" if paper is None else f"{paper[0]:.1f} | {paper[1]:.1f}"
        if paper is None:
            paper_s = " | "
        lines.append(
            f"| {row['detector']} | {row['method']} | "
            f"{row['auprc_mean']:.2f} ± {row['auprc_std']:.2f} | "
            f"{row['recall_mean']:.2f} ± {row['recall_std']:.2f} | {paper_s} |"
        )
    lines.append("")
    if extra.get("forecast"):
        lines.append("## Class-conditional one-step forecast error")
        lines.append("")
        lines.append("```")
        lines.append(json.dumps(extra["forecast"], indent=2))
        lines.append("```")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


def load_dataset(name, root):
    if name == "synthetic":
        return make_synthetic()
    if name == "elliptic":
        return load_elliptic(os.path.join(root, "elliptic"))
    if name == "dgraph":
        return load_dgraph(os.path.join(root, "dgraph", "dgraphfin.npz"))
    if name == "ieee":
        return load_ieee(os.path.join(root, "ieee"))
    raise ValueError(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unofficial NormCast reproduction")
    parser.add_argument("--dataset", default="elliptic", choices=["elliptic", "dgraph", "ieee", "synthetic"])
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--detectors", default="xgb,sage")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--tasks", default="main,forecast,plot")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--retune", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    ds = load_dataset(args.dataset, args.data_root)
    keep = variable_columns(ds.X, ds.t_index, ds.train_t)
    print(describe(ds) + f" kept_features={int(keep.sum())}/{ds.X.shape[1]}")
    ds.X = np.ascontiguousarray(ds.X[:, keep])
    X = ds.X
    seeds = [0] if args.quick else [int(s) for s in args.seeds.split(",") if s != ""]
    epochs = args.epochs if args.epochs is not None else (40 if args.quick else FORECAST_EPOCHS)
    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    tasks = set(args.tasks.split(","))

    # Validation normalization for tuning is global, fit on the tuning train windows only.
    print("fitting global normalization for hyperparameter selection")
    tune_out = _apply_norm(ds, X, dict(method="global"), ds.tune_train_t, [], seed=0, epochs=1)
    hparam_path = os.path.join(args.out, f"hparams_{ds.name}.json")
    hparams = {}
    if os.path.exists(hparam_path) and not args.retune and not args.quick:
        with open(hparam_path) as f:
            hparams = json.load(f)
        print("loaded", hparam_path)
    if "xgb" in detectors and "xgb" not in hparams:
        print("tuning xgboost under global normalization")
        hparams["xgb"] = tune_xgb(ds, tune_out.Z, ds.y, args.quick)
    if "sage" in detectors and "sage" not in hparams:
        print("tuning graphsage under global normalization")
        hparams["sage"] = tune_sage(ds, tune_out.Z, args.quick)
    hparams = {k: v for k, v in hparams.items() if k in detectors}
    with open(hparam_path, "w") as f:
        json.dump(hparams, f, indent=2, default=float)

    extra = {}
    records = []
    curves = {}
    surprises = []
    if "main" in tasks:
        print("temporal split")
        records, curves, surprises = run_methods(ds, X, hparams, seeds, epochs, METHODS)
        print("random split reference (global normalization, fixed partition)")
        records.extend(run_random_reference(ds, X, hparams, seeds))
    if "ablation" in tasks:
        extra["ablation"] = run_ablation(ds, X, hparams, seeds, epochs)
    if "bursts" in tasks:
        extra["bursts"] = run_bursts(ds, X, hparams, epochs, seed=seeds[0])
    if "retrain" in tasks:
        extra["retrain"] = run_retrain(ds, X, hparams, epochs, seed=seeds[0])
    if "forecast" in tasks:
        print("class-conditional forecast error")
        extra["forecast"] = class_forecast_error(ds, X, epochs=epochs, n_sub=1 if args.quick else 3)
        print(extra["forecast"])
    rows = _aggregate(records)
    summary = {"dataset": ds.name, "rows": rows, "records": records, "extra": extra, "hparams": hparams}
    with open(os.path.join(args.out, f"{ds.name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    text = _write_summary(os.path.join(args.out, f"{ds.name}_SUMMARY.md"), ds, rows, extra)
    print(text)
    if "plot" in tasks and curves:
        surprise = {}
        for name, table, _nparam in surprises:
            if name == "normcast":
                surprise = {int(k): float(v) for k, v in table.items() if int(k) in set(ds.window_labels[t] for t in ds.test_t)}
        # curves currently mix detectors because both append into the same name.
        # Keep the xgb curves, which were appended first only when xgb is enabled.
        # run_methods appends xgb by_window into curves[name]. If both detectors
        # run, sage does not append. Good.
        _plot(os.path.join(args.out, f"{ds.name}_over_time.png"), ds, curves, surprise)
    return rows


if __name__ == "__main__":
    main()
