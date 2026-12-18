"""Forecast normalization (Sec. 3.3-3.5) and the baselines in Sec. 4.1.

The walk is causal. Scoring window w uses only statistics from windows
that have already closed, except for the offline in-window baseline and
for the first L training windows, which the paper normalizes with their
own realized statistics because a full lookback does not yet exist.
"""

from dataclasses import dataclass

import numpy as np

from .common import EMA_ALPHA, FORECAST_EPOCHS, KAPPA, LOG_EPS
from .forecaster import DistributionForecaster
from .stats import (
    calendar_features,
    fill_remaining,
    forward_fill_time,
    safe_scale,
    shrink_stats,
    window_cohort_stats,
    zscore_fit,
)


@dataclass
class NormOutput:
    Z: np.ndarray
    surprise_l2: dict
    n_parameters: int


def _batch_at(m_z, s_z, w, label, lookback, kind):
    """One window: history (C*D, L, 2), calendar (C*D, 2), target (C*D, 2)."""
    hm = np.transpose(m_z[w - lookback:w], (1, 2, 0))
    hs = np.transpose(s_z[w - lookback:w], (1, 2, 0))
    hist = np.stack([hm, hs], axis=-1).reshape(-1, lookback, 2)
    target = np.stack([m_z[w], s_z[w]], axis=-1).reshape(-1, 2)
    cal_vec = calendar_features(label, kind)
    cal = np.repeat(cal_vec[None, :], hist.shape[0], axis=0)
    return hist, cal, target


def _collect(m_z, s_z, times, labels, lookback, kind):
    hists, cals, targets = [], [], []
    used = []
    for w in times:
        w = int(w)
        if w < lookback:
            continue
        hist, cal, target = _batch_at(m_z, s_z, w, labels[w], lookback, kind)
        hists.append(hist)
        cals.append(cal)
        targets.append(target)
        used.append(w)
    if not hists:
        return None
    return np.concatenate(hists), np.concatenate(cals), np.concatenate(targets), used


def normalize(
    X,
    t_index,
    finest,
    parent,
    window_labels,
    train_t,
    adapt_t,
    method,
    lookback,
    calendar,
    seed=0,
    epochs=FORECAST_EPOCHS,
    ttu=True,
    use_frequency=True,
    use_scale=True,
    use_surprise=True,
    stat="robust",
    kappa=KAPPA,
    ema_alpha=EMA_ALPHA,
    X_stats=None,
):
    """Normalize every row.

    X is the feature matrix that is normalized (the values). X_stats, when
    given, is the matrix the window statistics are computed from. The fraud
    burst experiment passes a contaminated matrix as X_stats and the original
    matrix as X, matching Sec. 4.5: statistics see the burst, the evaluated
    transactions keep their original features.

    method: global, inwindow, prev, ema, normcast.
    adapt_t: windows that receive the test-time update after they close.
    """
    X = np.asarray(X, dtype=np.float64)
    X_stat = X if X_stats is None else np.asarray(X_stats, dtype=np.float64)
    n, d = X.shape
    n_t = int(t_index.max()) + 1
    n_c = len(parent)
    train_t = [int(t) for t in train_t]
    adapt_set = set(int(t) for t in adapt_t)
    train_sorted = sorted(set(train_t))
    realized_windows = set(train_sorted[:lookback])

    if method == "global":
        rows = np.isin(t_index, train_t)
        mu = X[rows].mean(axis=0)
        sig = X[rows].std(axis=0)
        sig = np.where(sig < LOG_EPS, 1.0, sig)
        Z = (X - mu) / sig
        return NormOutput(Z.astype(np.float64), {}, 0)

    loc, scale, cnt = window_cohort_stats(X_stat, t_index, finest, parent, n_t, how=stat)
    if n_c > 1:
        loc, scale = shrink_stats(loc, scale, cnt, parent, kappa=kappa)
    loc = fill_remaining(forward_fill_time(loc), train_t)
    scale = safe_scale(fill_remaining(forward_fill_time(scale), train_t))
    log_s = np.log(scale + LOG_EPS)

    mu_m, sig_m, act_m = zscore_fit(loc, train_t)
    mu_s, sig_s, act_s = zscore_fit(log_s, train_t)
    active = act_m & act_s
    m_z = np.clip((loc - mu_m) / sig_m, -30.0, 30.0)
    s_z = np.clip((log_s - mu_s) / sig_s, -30.0, 30.0)
    m_z = np.where(active, m_z, 0.0)
    s_z = np.where(active, s_z, 0.0)
    train_scale = safe_scale(np.mean(scale[train_sorted], axis=0))

    model = None
    n_parameters = 0
    if method == "normcast":
        model = DistributionForecaster(
            lookback, cal_dim=2, use_frequency=use_frequency, seed=seed,
        )
        n_parameters = model.n_parameters()
        packed = _collect(m_z, s_z, train_sorted, window_labels, lookback, calendar)
        if packed is not None:
            hist, cal, target, used = packed
            act = np.tile(active.reshape(-1), len(used))
            model.fit(
                hist, cal, target, act, epochs=epochs, scale_loss=use_scale,
            )

    surprise_on = method == "normcast" and use_surprise
    width = d * (2 if surprise_on else 1)
    Z = np.zeros((n, width), dtype=np.float64)
    surprise_l2 = {}
    r_prev = np.zeros((n_c, d), dtype=np.float64)
    prev_l = prev_s = None
    ema_l = ema_s = None
    active_flat = active.reshape(-1)

    for w in range(n_t):
        realized_l = loc[w]
        realized_s = safe_scale(scale[w])
        if method == "inwindow":
            mhat, shat = realized_l, realized_s
        elif method == "prev":
            # The first window has no closed predecessor.
            mhat, shat = (realized_l, realized_s) if prev_l is None else (prev_l, prev_s)
        elif method == "ema":
            mhat, shat = (realized_l, realized_s) if ema_l is None else (ema_l, ema_s)
        elif method == "normcast" and (w in realized_windows or w < lookback):
            mhat, shat = realized_l, realized_s
        elif method == "normcast":
            hist, cal, _ = _batch_at(m_z, s_z, w, window_labels[w], lookback, calendar)
            pred, _ = model.forward(hist, cal)
            pred = pred.reshape(n_c, d, 2)
            mhat = pred[:, :, 0] * sig_m + mu_m
            log_hat = np.clip(pred[:, :, 1] * sig_s + mu_s, -20.0, 20.0)
            shat = safe_scale(np.exp(log_hat) - LOG_EPS)
            mhat = np.where(active, mhat, mu_m)
            shat = np.where(active, shat, train_scale)
            if not use_scale:
                shat = train_scale
        else:
            raise ValueError(method)

        rows = np.flatnonzero(t_index == w)
        if len(rows):
            c = finest[rows]
            z = (X[rows] - mhat[c]) / (shat[c] + LOG_EPS)
            if surprise_on:
                z = np.concatenate([z, r_prev[c]], axis=1)
            Z[rows] = z

        residual = (realized_l - mhat) / (shat + LOG_EPS)
        surprise_l2[int(window_labels[w])] = float(np.linalg.norm(residual[0]))
        r_prev = residual

        if model is not None and ttu and w in adapt_set and w >= lookback:
            hist, cal, target = _batch_at(m_z, s_z, w, window_labels[w], lookback, calendar)
            model.sgd_step(hist, cal, target, active_flat, scale_loss=use_scale)

        prev_l, prev_s = realized_l, realized_s
        if ema_l is None:
            ema_l, ema_s = realized_l.copy(), realized_s.copy()
        else:
            ema_l = (1.0 - ema_alpha) * ema_l + ema_alpha * realized_l
            ema_s = (1.0 - ema_alpha) * ema_s + ema_alpha * realized_s

    return NormOutput(Z, surprise_l2, n_parameters)


def global_from_rows(X, train_idx):
    """Global mean/std fit on an arbitrary row subset (random split)."""
    mu = X[train_idx].mean(axis=0)
    sig = X[train_idx].std(axis=0)
    sig = np.where(sig < LOG_EPS, 1.0, sig)
    return (X - mu) / sig
