"""Detectors used in the paper: XGBoost, a 2-layer mean GraphSAGE, and a GRU.

GraphSAGE and the GRU are trained with numpy so the reproduction does not
depend on PyTorch. Hyperparameters of the detectors are chosen once under
global normalization and then kept fixed; only the input normalization changes.
"""

import math

import numpy as np
import scipy.sparse as sp

from .optim import Adam


def _unique_edges(edges):
    if len(edges) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    edges = np.unique(edges, axis=0)
    return edges[edges[:, 0] != edges[:, 1]]


def adjacency(edges, n):
    """Row-normalized adjacency. edges are (source, destination): destination aggregates source."""
    if len(edges) == 0:
        return sp.csr_matrix((n, n), dtype=np.float64)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    data = np.ones(len(src), dtype=np.float64)
    A = sp.csr_matrix((data, (dst, src)), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = 1.0 / deg[nz]
    return sp.diags(inv) @ A


def induced_edges(edges, nodes, n_total):
    """Renumber edges whose two ends both lie in `nodes`."""
    pos = np.full(n_total, -1, dtype=np.int64)
    pos[nodes] = np.arange(len(nodes))
    if len(edges) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    src = edges[:, 0]
    dst = edges[:, 1]
    ok = (pos[src] >= 0) & (pos[dst] >= 0)
    return _unique_edges(np.stack([pos[src[ok]], pos[dst[ok]]], 1))


def causal_induced_edges(edges, edge_t, t_index, nodes, n_total):
    """Keep an undirected edge only in the forward direction of time.

    A message may flow from u to v when u's window is at most v's window and
    the edge's own window is at most v's window. Same-window pairs stay
    bidirectional because both directions satisfy the test.
    """
    pos = np.full(n_total, -1, dtype=np.int64)
    pos[nodes] = np.arange(len(nodes))
    if len(edges) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    src = edges[:, 0]
    dst = edges[:, 1]
    ok = (pos[src] >= 0) & (pos[dst] >= 0) & (t_index[src] >= 0) & (t_index[dst] >= 0)
    src, dst, et = src[ok], dst[ok], edge_t[ok]
    ts = t_index[src]
    td = t_index[dst]
    keep = (ts <= td) & (et <= td)
    return _unique_edges(np.stack([pos[src[keep]], pos[dst[keep]]], 1))


def slice_graph(ds, t_values):
    """Node features, labels and edges for the windows in t_values."""
    nodes = np.flatnonzero(np.isin(ds.t_index, t_values))
    if ds.edge_t.size and np.any(ds.edge_t >= 0):
        edges = causal_induced_edges(ds.edges, ds.edge_t, ds.t_index, nodes, len(ds.y))
    else:
        edges = induced_edges(ds.edges, nodes, len(ds.y))
    return nodes, edges


class GraphSAGE:
    """Two-layer mean aggregator. Self and neighbor features have separate maps."""

    def __init__(self, in_dim, hidden, seed, dropout):
        rng = np.random.default_rng(seed)
        self.dropout = dropout
        self.params = {
            "Ws1": rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, hidden)),
            "Wn1": rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, hidden)),
            "b1": np.zeros(hidden),
            "Ws2": rng.normal(0, math.sqrt(2.0 / hidden), (hidden, hidden)),
            "Wn2": rng.normal(0, math.sqrt(2.0 / hidden), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "Wo": rng.normal(0, math.sqrt(1.0 / hidden), (hidden, 1)),
            "bo": np.zeros(1),
        }
        for k, v in self.params.items():
            self.params[k] = np.asarray(v, dtype=np.float64)
        self._names = list(self.params)

    def param_list(self):
        return [self.params[name] for name in self._names]

    def forward(self, X, A, training, rng):
        agg1 = A @ X
        z1 = X @ self.params["Ws1"] + agg1 @ self.params["Wn1"] + self.params["b1"]
        m1 = z1 > 0
        h1 = z1 * m1
        d1 = None
        if training and self.dropout > 0:
            d1 = (rng.random(h1.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
            h1 = h1 * d1
        agg2 = A @ h1
        z2 = h1 @ self.params["Ws2"] + agg2 @ self.params["Wn2"] + self.params["b2"]
        m2 = z2 > 0
        h2 = z2 * m2
        d2 = None
        if training and self.dropout > 0:
            d2 = (rng.random(h2.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
            h2 = h2 * d2
        logit = (h2 @ self.params["Wo"] + self.params["bo"]).ravel()
        cache = {
            "X": X, "agg1": agg1, "m1": m1, "h1": h1, "d1": d1,
            "agg2": agg2, "m2": m2, "h2": h2, "d2": d2,
        }
        return logit, cache

    def backward(self, cache, g_logit, A):
        g_col = g_logit[:, None]
        g_h2 = g_col @ self.params["Wo"].T
        g_wo = cache["h2"].T @ g_col
        g_bo = np.array([g_logit.sum()])
        if cache["d2"] is not None:
            g_h2 = g_h2 * cache["d2"]
        g_z2 = g_h2 * cache["m2"]
        g_h1 = g_z2 @ self.params["Ws2"].T
        g_agg2 = g_z2 @ self.params["Wn2"].T
        g_ws2 = cache["h1"].T @ g_z2
        g_wn2 = cache["agg2"].T @ g_z2
        g_b2 = g_z2.sum(axis=0)
        g_h1 = g_h1 + A.T @ g_agg2
        if cache["d1"] is not None:
            g_h1 = g_h1 * cache["d1"]
        g_z1 = g_h1 * cache["m1"]
        g_ws1 = cache["X"].T @ g_z1
        g_wn1 = cache["agg1"].T @ g_z1
        g_b1 = g_z1.sum(axis=0)
        grads = {
            "Ws1": g_ws1, "Wn1": g_wn1, "b1": g_b1,
            "Ws2": g_ws2, "Wn2": g_wn2, "b2": g_b2,
            "Wo": g_wo, "bo": g_bo,
        }
        return [grads[name] for name in self._names]


def bce_with_logits(logit, y, pos_weight):
    """Mean weighted logistic loss and d(loss)/d(logit). y is 0/1."""
    y = y.astype(np.float64)
    logit = np.clip(logit, -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-logit))
    grad = -pos_weight * y * (1.0 - sig) + (1.0 - y) * sig
    grad = grad / max(len(y), 1)
    softplus = np.maximum(logit, 0) + np.log1p(np.exp(-np.abs(logit)))
    softplus_neg = np.maximum(-logit, 0) + np.log1p(np.exp(-np.abs(logit)))
    loss = pos_weight * y * softplus_neg + (1.0 - y) * softplus
    return float(loss.mean()), grad


def _logit_grad(logit, y, pos_weight, q_by_node=None):
    """Gradient of the mean logistic loss on labeled nodes. Unlabeled grad is 0.

    q_by_node, when given, multiplies each labeled node's contribution. GroupDRO
    uses it to up-weight the windows with the larger loss. The per-window loss
    is normalized by that window's count inside the caller, and q_by_node
    already carries the group weight divided by the group size.
    """
    grad = np.zeros_like(logit)
    labeled = np.flatnonzero(y >= 0)
    if len(labeled) == 0:
        return 0.0, grad
    if q_by_node is None:
        loss, g = bce_with_logits(logit[labeled], y[labeled], pos_weight)
        grad[labeled] = g
        return loss, grad
    # Caller passes a weight per labeled node that already sums like a mixture
    # of per-window mean losses. Recompute the pointwise grad without the 1/n.
    y_l = y[labeled].astype(np.float64)
    logit_l = np.clip(logit[labeled], -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-logit_l))
    point = -pos_weight * y_l * (1.0 - sig) + (1.0 - y_l) * sig
    grad[labeled] = point * q_by_node[labeled]
    softplus = np.maximum(logit_l, 0) + np.log1p(np.exp(-np.abs(logit_l)))
    softplus_neg = np.maximum(-logit_l, 0) + np.log1p(np.exp(-np.abs(logit_l)))
    point_loss = pos_weight * y_l * softplus_neg + (1.0 - y_l) * softplus
    loss = float(np.sum(point_loss * q_by_node[labeled]))
    return loss, grad


def _clip_grads(grads, max_norm=5.0):
    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        return [g * scale for g in grads]
    return grads


def train_graphsage(X, y, edges, t_index, epochs, lr, hidden, dropout, seed,
                    pos_weight, groupdro=False, dro_step=0.01, val_fn=None, patience=8):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    A = adjacency(edges, X.shape[0])
    model = GraphSAGE(X.shape[1], hidden, seed, dropout)
    opt = Adam(model.param_list(), lr=lr)
    rng = np.random.default_rng(seed)
    windows = np.unique(t_index[t_index >= 0])
    q = np.ones(len(windows), dtype=np.float64) / max(len(windows), 1)
    w_to_i = {int(w): i for i, w in enumerate(windows)}
    best_score = -np.inf
    best_epoch = epochs
    best_params = None
    wait = 0
    last = None
    for epoch in range(epochs):
        logit, cache = model.forward(X, A, training=True, rng=rng)
        if not groupdro:
            loss, grad = _logit_grad(logit, y, pos_weight)
        else:
            losses = []
            weights = np.zeros(len(y), dtype=np.float64)
            for w in windows:
                idx = np.flatnonzero((t_index == w) & (y >= 0))
                if len(idx) == 0:
                    losses.append(0.0)
                    continue
                loss_w, _ = bce_with_logits(logit[idx], y[idx], pos_weight)
                losses.append(loss_w)
                weights[idx] = q[w_to_i[int(w)]] / len(idx)
            loss, grad = _logit_grad(logit, y, pos_weight, q_by_node=weights)
            losses = np.asarray(losses, dtype=np.float64)
            q = q * np.exp(dro_step * losses)
            q = q / max(q.sum(), 1e-12)
        opt.step(model.param_list(), _clip_grads(model.backward(cache, grad, A)))
        last = loss
        if val_fn is not None:
            score = val_fn(model)
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_params = {k: v.copy() for k, v in model.params.items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_params is not None:
        model.params = best_params
    model.best_epoch = best_epoch if val_fn is not None else epochs
    model._last_loss = last
    return model


def predict_graphsage(model, X, edges):
    X = np.asarray(X, dtype=np.float64)
    A = adjacency(edges, X.shape[0])
    logit, _ = model.forward(X, A, training=False, rng=None)
    logit = np.clip(logit, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logit))


def train_xgb(X, y, params, seed, eval_X=None, eval_y=None):
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        min_child_weight=float(params.get("min_child_weight", 1.0)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        scale_pos_weight=float(params.get("scale_pos_weight", 1.0)),
        objective="binary:logistic",
        tree_method="hist",
        eval_metric="aucpr",
        random_state=int(seed),
        n_jobs=int(params.get("n_jobs", 8)),
        early_stopping_rounds=params.get("early_stopping_rounds"),
    )
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(np.int32)
    if eval_X is not None and params.get("early_stopping_rounds"):
        model.fit(X, y, eval_set=[(np.asarray(eval_X, dtype=np.float32), np.asarray(eval_y).astype(np.int32))], verbose=False)
    else:
        # A fresh classifier without early stopping. Passing None through the
        # constructor is enough; do not also hand it an eval set.
        model.set_params(early_stopping_rounds=None)
        model.fit(X, y, verbose=False)
    return model


def predict_xgb(model, X):
    return model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]


class GRUDetector:
    """One-layer GRU over the last `length` transactions of an account.

    Matches the PyTorch gate layout: reset, update, and candidate.
    """

    def __init__(self, in_dim, hidden, seed):
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(hidden)
        self.hidden = hidden
        self.params = {
            "W": rng.normal(0, scale, (3, in_dim, hidden)),
            "U": rng.normal(0, scale, (3, hidden, hidden)),
            "b": np.zeros((3, hidden)),
            "Wo": rng.normal(0, scale, (hidden, 1)),
            "bo": np.zeros(1),
        }
        for k, v in self.params.items():
            self.params[k] = np.asarray(v, dtype=np.float64)
        self._names = list(self.params)

    def param_list(self):
        return [self.params[name] for name in self._names]

    def forward(self, x):
        """x: (B, T, D). Returns logits (B,) and a cache for backward."""
        batch, steps, _ = x.shape
        h = np.zeros((batch, self.hidden), dtype=np.float64)
        gates = []
        hiddens = [h]
        for t in range(steps):
            xt = x[:, t]
            pre_r = xt @ self.params["W"][0] + h @ self.params["U"][0] + self.params["b"][0]
            pre_z = xt @ self.params["W"][1] + h @ self.params["U"][1] + self.params["b"][1]
            r = 1.0 / (1.0 + np.exp(-np.clip(pre_r, -40, 40)))
            z = 1.0 / (1.0 + np.exp(-np.clip(pre_z, -40, 40)))
            pre_n = xt @ self.params["W"][2] + (r * h) @ self.params["U"][2] + self.params["b"][2]
            n = np.tanh(np.clip(pre_n, -40, 40))
            h = (1.0 - z) * n + z * h
            gates.append((pre_r, pre_z, pre_n, r, z, n, xt))
            hiddens.append(h)
        logit = (h @ self.params["Wo"] + self.params["bo"]).ravel()
        return logit, {"gates": gates, "hiddens": hiddens, "x": x}

    def backward(self, cache, g_logit):
        g_col = g_logit[:, None]
        h_T = cache["hiddens"][-1]
        g_wo = h_T.T @ g_col
        g_bo = np.array([g_logit.sum()])
        g_h = g_col @ self.params["Wo"].T
        g_W = np.zeros_like(self.params["W"])
        g_U = np.zeros_like(self.params["U"])
        g_b = np.zeros_like(self.params["b"])
        for t in range(len(cache["gates"]) - 1, -1, -1):
            pre_r, pre_z, pre_n, r, z, n, xt = cache["gates"][t]
            h_prev = cache["hiddens"][t]
            # h = (1-z)*n + z*h_prev
            g_n = g_h * (1.0 - z)
            g_z = g_h * (h_prev - n)
            g_hprev = g_h * z
            g_pre_n = g_n * (1.0 - n * n)
            # n input uses r * h_prev
            g_W[2] += xt.T @ g_pre_n
            g_U[2] += (r * h_prev).T @ g_pre_n
            g_b[2] += g_pre_n.sum(axis=0)
            g_rh = g_pre_n @ self.params["U"][2].T
            g_r = g_rh * h_prev
            g_hprev = g_hprev + g_rh * r
            g_pre_z = g_z * (z * (1.0 - z))
            g_pre_r = g_r * (r * (1.0 - r))
            g_W[1] += xt.T @ g_pre_z
            g_U[1] += h_prev.T @ g_pre_z
            g_b[1] += g_pre_z.sum(axis=0)
            g_W[0] += xt.T @ g_pre_r
            g_U[0] += h_prev.T @ g_pre_r
            g_b[0] += g_pre_r.sum(axis=0)
            g_h = g_hprev + g_pre_z @ self.params["U"][1].T + g_pre_r @ self.params["U"][0].T
        grads = {"W": g_W, "U": g_U, "b": g_b, "Wo": g_wo, "bo": g_bo}
        return [grads[name] for name in self._names]


def train_gru(seqs, labels, epochs, lr, hidden, seed, pos_weight, batch_size=256):
    """seqs: list of (T, D) arrays, each ending at the transaction to score."""
    if len(seqs) == 0:
        raise ValueError("no sequences")
    in_dim = seqs[0].shape[1]
    model = GRUDetector(in_dim, hidden, seed)
    opt = Adam(model.param_list(), lr=lr)
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(seqs)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            ix = order[start:start + batch_size]
            batch = _pad([seqs[i] for i in ix])
            logit, cache = model.forward(batch)
            loss, grad = bce_with_logits(logit, labels[ix], pos_weight)
            opt.step(model.param_list(), model.backward(cache, grad))
    return model


def predict_gru(model, seqs, batch_size=512):
    out = np.zeros(len(seqs), dtype=np.float64)
    for start in range(0, len(seqs), batch_size):
        batch = _pad(seqs[start:start + batch_size])
        logit, _ = model.forward(batch)
        logit = np.clip(logit, -40, 40)
        out[start:start + len(batch)] = 1.0 / (1.0 + np.exp(-logit))
    return out


def _pad(seqs):
    length = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    out = np.zeros((len(seqs), length, dim), dtype=np.float64)
    for i, s in enumerate(seqs):
        out[i, length - len(s):] = s
    return out


def account_sequences(Z, y, account, t_index, time_rank, indices, length=20):
    """For each row in `indices`, the last `length` transactions of its account, ending at that row.

    time_rank orders rows inside an account. Earlier rows only; the current
    row is included and no future row is.
    """
    order = np.lexsort((time_rank, account))
    # position of each row inside its account, in time order
    seqs = []
    labels = []
    keep = []
    # Build slices per account.
    accounts_sorted = account[order]
    cuts = np.flatnonzero(np.diff(accounts_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(order)]
    pos = np.empty(len(account), dtype=np.int64)
    for s, e in zip(starts, ends):
        pos[order[s:e]] = np.arange(e - s)
        # store the row ids for this account on the fly via a dict if needed
    wanted = set(int(i) for i in indices if y[i] >= 0)
    # Second pass: materialize sequences only for wanted rows. For large N
    # a dict of lists is clearer than the position array alone.
    groups = {}
    for row in order:
        groups.setdefault(int(account[row]), []).append(int(row))
    for row in indices:
        row = int(row)
        if row not in wanted:
            continue
        hist = groups[int(account[row])]
        # hist is time-sorted. Find this row.
        upto = hist.index(row)
        chosen = hist[max(0, upto - length + 1):upto + 1]
        seqs.append(Z[chosen])
        labels.append(int(y[row]))
        keep.append(row)
    return seqs, np.asarray(labels, dtype=np.int64), np.asarray(keep, dtype=np.int64)
