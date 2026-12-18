"""Label-free window statistics and cohort shrinkage (Sec. 3.2)."""

import numpy as np

from .common import KAPPA, LOG_EPS, MAD_SCALE


def robust_location_scale(rows):
    """Per-feature median and scaled MAD. rows: (n, d)."""
    med = np.median(rows, axis=0)
    mad = MAD_SCALE * np.median(np.abs(rows - med), axis=0)
    return med, mad


def mean_location_scale(rows):
    return rows.mean(axis=0), rows.std(axis=0)


def variable_columns(X, t_index, train_t, eps=1e-8):
    """Drop features whose within-window MAD is ~0 on every training window.

    The paper drops the time-step feature for this reason: it is constant
    inside a window, so its MAD is zero, and it only indexes time.
    """
    keep = np.zeros(X.shape[1], dtype=bool)
    for t in train_t:
        rows = X[t_index == t]
        if len(rows) == 0:
            continue
        _, mad = robust_location_scale(rows)
        keep |= mad > eps
    if not np.any(keep):
        keep[:] = True
    return keep


def ancestor_chains(parent):
    chains = []
    for f in range(len(parent)):
        chain = []
        c = f
        seen = set()
        while c >= 0 and c not in seen:
            seen.add(c)
            chain.append(c)
            c = int(parent[c])
        chains.append(chain)
    return chains


def window_cohort_stats(X, t_index, finest, parent, n_t, how="robust"):
    """Robust (or mean/std) statistics for every cohort and window.

    A row belongs to its finest cohort and to every ancestor, so the
    population cohort sees all rows. Returns location, scale, counts
    with shapes (W, C, D) and (W, C).
    """
    n = X.shape[0]
    d = X.shape[1]
    n_c = len(parent)
    loc = np.full((n_t, n_c, d), np.nan, dtype=np.float64)
    scale = np.full((n_t, n_c, d), np.nan, dtype=np.float64)
    cnt = np.zeros((n_t, n_c), dtype=np.int64)
    stat_fn = robust_location_scale if how == "robust" else mean_location_scale

    if n_c == 1:
        for t in range(n_t):
            rows = X[t_index == t]
            if len(rows) == 0:
                continue
            cnt[t, 0] = len(rows)
            loc[t, 0], scale[t, 0] = stat_fn(rows)
        return loc, scale, cnt

    chains = ancestor_chains(parent)
    # Explode each row onto its ancestor chain, then aggregate by (t, cohort).
    pieces_row = []
    pieces_coh = []
    for f, chain in enumerate(chains):
        sel = np.flatnonzero(finest == f)
        if len(sel) == 0:
            continue
        for c in chain:
            pieces_row.append(sel)
            pieces_coh.append(np.full(len(sel), c, dtype=np.int64))
    if not pieces_row:
        return loc, scale, cnt
    rows = np.concatenate(pieces_row)
    coh = np.concatenate(pieces_coh)
    key = t_index[rows].astype(np.int64) * n_c + coh
    order = np.argsort(key, kind="mergesort")
    key = key[order]
    rows = rows[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(key)]
    for s, e in zip(starts, ends):
        k = int(key[s])
        t, c = divmod(k, n_c)
        if t < 0 or t >= n_t:
            continue
        block = X[rows[s:e]]
        cnt[t, c] = e - s
        loc[t, c], scale[t, c] = stat_fn(block)
    return loc, scale, cnt


def shrink_stats(loc, scale, cnt, parent, kappa=KAPPA):
    """Shrink each cohort toward its parent: lambda = n / (n + kappa).

    Parents are shrunk first. parent[c] must be -1 or a strictly smaller
    index so the pass is top-down.
    """
    out_l = np.array(loc, dtype=np.float64, copy=True)
    out_s = np.array(scale, dtype=np.float64, copy=True)
    for c, p in enumerate(parent):
        p = int(p)
        if p < 0:
            continue
        if p >= c:
            raise ValueError("parent index must be smaller than the child index")
        n = cnt[:, c].astype(np.float64)[:, None]
        lam = n / (n + kappa)
        base_l = out_l[:, p, :]
        base_s = out_s[:, p, :]
        valid = np.isfinite(loc[:, c, 0])
        mixed_l = lam * loc[:, c, :] + (1.0 - lam) * base_l
        mixed_s = lam * scale[:, c, :] + (1.0 - lam) * base_s
        out_l[:, c, :] = np.where(valid[:, None], mixed_l, base_l)
        out_s[:, c, :] = np.where(valid[:, None], mixed_s, base_s)
    return out_l, out_s


def forward_fill_time(arr):
    """Fill empty windows with the previous finite statistic. arr: (W, C, D)."""
    out = np.array(arr, dtype=np.float64, copy=True)
    last = np.full(out.shape[1:], np.nan, dtype=np.float64)
    for t in range(out.shape[0]):
        cur = out[t]
        good = np.isfinite(cur[:, 0])
        filled = np.where(good[:, None], cur, last)
        out[t] = filled
        last = np.where(np.isfinite(filled[:, 0])[:, None], filled, last)
    return out


def fill_remaining(arr, train_t):
    """Replace leftover NaNs with the training-window mean of that series."""
    mu = np.nanmean(arr[list(train_t)], axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    out = np.array(arr, dtype=np.float64, copy=True)
    bad = ~np.isfinite(out)
    if np.any(bad):
        tiled = np.broadcast_to(mu, out.shape)
        out[bad] = tiled[bad]
    return out


def zscore_fit(arr, train_t):
    """Mean and std of each series over training windows. arr: (W, C, D)."""
    block = arr[list(train_t)]
    mu = np.mean(block, axis=0)
    sig = np.std(block, axis=0)
    active = np.isfinite(mu) & np.isfinite(sig) & (sig > 1e-6)
    sig_safe = np.where(active, sig, 1.0)
    mu_safe = np.where(np.isfinite(mu), mu, 0.0)
    return mu_safe, sig_safe, active


def calendar_features(label, kind):
    """Two cyclic covariates. Periods follow the window definitions in Sec. 4.1."""
    label = float(label)
    if kind == "elliptic":
        # Biweekly steps; 26 steps is about a year.
        period = 26.0
    elif kind == "dgraph":
        period = 12.0
    elif kind == "daily":
        period = 7.0
    else:
        return np.zeros(2, dtype=np.float64)
    ang = 2.0 * np.pi * (label % period) / period
    return np.array([np.sin(ang), np.cos(ang)], dtype=np.float64)


def safe_scale(scale):
    return np.maximum(scale, LOG_EPS)
