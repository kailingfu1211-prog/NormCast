"""Dataset loaders.

Elliptic follows the original split: train on time steps 1-34, test on
35-49. Steps 30-34 are the validation slice used only to choose detector
hyperparameters. DGraph-Fin assigns each user the earliest incident edge
timestamp and bins those times into 30-day windows; the last 20% of
windows are test and the 10% before them are validation. IEEE-CIS uses
daily windows from TransactionDT and the same 70/10/20 rule. Its cohort
hierarchy is the population, then ProductCD x card type (card6), then an
account proxy built from card1 and addr1. If that proxy would make the
dense statistic tensor larger than the memory budget, the loader stops at
the product x card cohort and says so.
"""

from dataclasses import dataclass
import os

import numpy as np
import pandas as pd


@dataclass
class FraudData:
    name: str
    X: np.ndarray
    y: np.ndarray
    t_index: np.ndarray
    window_labels: np.ndarray
    cohort: np.ndarray
    parent: np.ndarray
    edges: np.ndarray
    edge_t: np.ndarray
    lookback: int
    calendar: str
    train_t: np.ndarray
    tune_train_t: np.ndarray
    val_t: np.ndarray
    test_t: np.ndarray
    account: np.ndarray
    weeks_per_step: float


def _labels_to_index(labels):
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    uniq.sort()
    index = np.searchsorted(uniq, labels)
    return index.astype(np.int64), uniq


def temporal_slices(window_labels, train_end, val_start, test_start):
    labels = np.asarray(window_labels)
    train = np.flatnonzero(labels <= train_end)
    tune = np.flatnonzero(labels < val_start)
    val = np.flatnonzero((labels >= val_start) & (labels <= train_end))
    test = np.flatnonzero(labels >= test_start)
    return train, tune, val, test


def fraction_slices(n_windows):
    n_test = max(1, int(round(0.2 * n_windows)))
    n_val = max(1, int(round(0.1 * n_windows)))
    if n_test + n_val >= n_windows:
        n_val = max(1, n_windows - n_test - 1)
    test = np.arange(n_windows - n_test, n_windows)
    val = np.arange(n_windows - n_test - n_val, n_windows - n_test)
    train = np.arange(0, n_windows - n_test - n_val)
    return train, train.copy(), val, test


def make_synthetic(n_windows=36, n_per=60, n_features=3, seed=0):
    """Drifting normal class plus a rare shifted fraud class, one cohort."""
    rng = np.random.default_rng(seed)
    xs, ys, ts = [], [], []
    for w in range(n_windows):
        x = rng.normal(0.25 * w, 1.0, size=(n_per, n_features))
        y = np.zeros(n_per, dtype=np.int8)
        x[:4, 0] += 6.0
        y[:4] = 1
        xs.append(x)
        ys.append(y)
        ts.append(np.full(n_per, w, dtype=np.int64))
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    t_index = np.concatenate(ts)
    labels = np.arange(n_windows)
    n = len(y)
    # A few within-window edges so GraphSAGE has something to aggregate.
    edges = []
    for w in range(n_windows):
        base = w * n_per
        for i in range(0, n_per - 1, 3):
            edges.append((base + i, base + i + 1))
    edges = np.asarray(edges, dtype=np.int64)
    train, tune, val, test = fraction_slices(n_windows)
    return FraudData(
        name="synthetic",
        X=X,
        y=y,
        t_index=t_index,
        window_labels=labels,
        cohort=np.zeros(n, dtype=np.int64),
        parent=np.array([-1], dtype=np.int64),
        edges=edges,
        edge_t=np.full(len(edges), -1, dtype=np.int64),
        lookback=8,
        calendar="none",
        train_t=train,
        tune_train_t=tune,
        val_t=val,
        test_t=test,
        account=np.zeros(n, dtype=np.int64),
        weeks_per_step=1.0,
    )


def load_elliptic(root):
    feat_path = os.path.join(root, "elliptic_txs_features.csv")
    class_path = os.path.join(root, "elliptic_txs_classes.csv")
    edge_path = os.path.join(root, "elliptic_txs_edgelist.csv")
    for path in (feat_path, class_path, edge_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"missing {path}. Run download_data.py or place the three Elliptic csv files in {root}."
            )
    with open(feat_path) as handle:
        first = handle.readline()
    if first.startswith("txId"):
        # Elliptic++ publishes the same transactions with a header and extra
        # raw Bitcoin columns. The original feature block is the time step,
        # the local features and the aggregate features (166 columns, of which
        # the time step is later dropped because its within-window MAD is 0).
        feat = pd.read_csv(feat_path)
        keep = [
            c for c in feat.columns
            if c == "txId" or str(c).startswith("Time") or str(c).startswith("Local_")
            or str(c).startswith("Aggregate_")
        ]
        feat = feat[keep]
    else:
        feat = pd.read_csv(feat_path, header=None)
    classes = pd.read_csv(class_path)
    edges = pd.read_csv(edge_path)
    tx = feat.iloc[:, 0].astype(np.int64).to_numpy()
    time = feat.iloc[:, 1].astype(np.int64).to_numpy()
    X = feat.iloc[:, 2:].to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    class_col = "class" if "class" in classes.columns else classes.columns[1]
    id_col = "txId" if "txId" in classes.columns else classes.columns[0]
    cls_map = classes.set_index(id_col)[class_col].astype(str)
    cls = cls_map.reindex(tx).fillna("unknown").to_numpy()
    y = np.full(len(tx), -1, dtype=np.int8)
    y[cls == "2"] = 0
    y[cls == "1"] = 1
    t_index, labels = _labels_to_index(time)
    id_to_row = {int(t): i for i, t in enumerate(tx)}
    src = edges.iloc[:, 0].map(id_to_row)
    dst = edges.iloc[:, 1].map(id_to_row)
    ok = src.notna() & dst.notna()
    src = src[ok].astype(np.int64).to_numpy()
    dst = dst[ok].astype(np.int64).to_numpy()
    undirected = np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)], 0)
    undirected = np.unique(undirected, axis=0)
    undirected = undirected[undirected[:, 0] != undirected[:, 1]]
    train, tune, val, test = temporal_slices(labels, train_end=34, val_start=30, test_start=35)
    return FraudData(
        name="elliptic",
        X=X,
        y=y,
        t_index=t_index,
        window_labels=labels.astype(np.int64),
        cohort=np.zeros(len(y), dtype=np.int64),
        parent=np.array([-1], dtype=np.int64),
        edges=undirected.astype(np.int64),
        edge_t=np.full(len(undirected), -1, dtype=np.int64),
        lookback=8,
        calendar="elliptic",
        train_t=train,
        tune_train_t=tune,
        val_t=val,
        test_t=test,
        account=np.zeros(len(y), dtype=np.int64),
        weeks_per_step=2.0,
    )


def load_dgraph(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing {path}. DGraph-Fin is distributed by its authors as dgraphfin.npz."
        )
    with np.load(path) as blob:
        X = blob["x"].astype(np.float64)
        y_raw = blob["y"].astype(np.int64)
        edges = blob["edge_index"]
        ts = blob["edge_timestamp"].astype(np.int64)
    if edges.shape[0] == 2 and edges.shape[1] != 2:
        edges = edges.T
    edges = edges.astype(np.int64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.full(len(y_raw), -1, dtype=np.int8)
    y[y_raw == 0] = 0
    y[y_raw == 1] = 1
    node_time = np.full(len(X), np.iinfo(np.int64).max)
    np.minimum.at(node_time, edges[:, 0], ts)
    np.minimum.at(node_time, edges[:, 1], ts)
    missing = node_time == np.iinfo(np.int64).max
    # Users with no edge have no timestamp. They stay out of every window.
    node_time[missing] = 0
    day_bin = np.where(missing, -1, (node_time - 1) // 30)
    present = day_bin >= 0
    t_index_present, labels = _labels_to_index(day_bin[present])
    t_index = np.full(len(X), -1, dtype=np.int64)
    t_index[present] = t_index_present
    # Edge window index in the same label space. Edges touching a missing
    # node are dropped later by the negative t_index.
    edge_bin = (ts - 1) // 30
    edge_t = np.searchsorted(labels, edge_bin).astype(np.int64)
    edge_t[(edge_bin < labels[0]) | (edge_bin > labels[-1])] = -1
    train, tune, val, test = fraction_slices(len(labels))
    src = edges[:, 0]
    dst = edges[:, 1]
    undirected_src = np.concatenate([src, dst])
    undirected_dst = np.concatenate([dst, src])
    undirected_t = np.concatenate([edge_t, edge_t])
    return FraudData(
        name="dgraph",
        X=X,
        y=y,
        t_index=t_index,
        window_labels=labels.astype(np.int64),
        cohort=np.zeros(len(y), dtype=np.int64),
        parent=np.array([-1], dtype=np.int64),
        edges=np.stack([undirected_src, undirected_dst], 1).astype(np.int64),
        edge_t=undirected_t.astype(np.int64),
        lookback=8,
        calendar="dgraph",
        train_t=train,
        tune_train_t=tune,
        val_t=val,
        test_t=test,
        account=np.arange(len(y), dtype=np.int64),
        weeks_per_step=30.0 / 7.0,
    )


def _one_hot(series, train_mask, name):
    values = series.fillna("missing").astype(str)
    known = set(values[train_mask].unique())
    columns = {}
    for level in sorted(known):
        columns[f"{name}={level}"] = (values == level).to_numpy(dtype=np.float64)
    return columns


def load_ieee(root, max_cohorts=4000):
    path = os.path.join(root, "train_transaction.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing {path}. IEEE-CIS is the Kaggle competition train_transaction.csv "
            "(and optionally train_identity.csv)."
        )
    tx = pd.read_csv(path)
    ident_path = os.path.join(root, "train_identity.csv")
    if os.path.exists(ident_path):
        ident = pd.read_csv(ident_path)
        tx = tx.merge(ident, on="TransactionID", how="left")
    day = (tx["TransactionDT"].to_numpy(dtype=np.int64) // 86400).astype(np.int64)
    y = tx["isFraud"].to_numpy(dtype=np.int8)
    product = tx["ProductCD"].fillna("missing").astype(str)
    card_type = tx["card6"].fillna("missing").astype(str) if "card6" in tx.columns else "missing"
    card1 = tx["card1"].fillna(-1).astype(np.int64).astype(str)
    addr1 = tx["addr1"].fillna(-1).astype(np.int64).astype(str) if "addr1" in tx.columns else "na"
    product_key = product + "|" + card_type
    account_key = card1 + "|" + addr1
    t_index, labels = _labels_to_index(day)
    train, tune, val, test = fraction_slices(len(labels))
    train_rows = np.isin(t_index, train)

    drop = {"TransactionID", "TransactionDT", "isFraud"}
    numeric = []
    for col in tx.columns:
        if col in drop or col in {"ProductCD", "card6"}:
            continue
        if pd.api.types.is_numeric_dtype(tx[col]) and tx[col].nunique(dropna=True) > 30:
            numeric.append(col)
    frame = tx[numeric].apply(pd.to_numeric, errors="coerce")
    # Impute with the training-window median. High-cardinality categoricals
    # are not one-hot encoded; low-cardinality ones are, using training levels.
    med = frame[train_rows].median(numeric_only=True)
    frame = frame.fillna(med).fillna(0.0)
    pieces = [frame.to_numpy(dtype=np.float64)]
    names = list(frame.columns)
    for col in tx.columns:
        if col in drop or col in numeric:
            continue
        if col in {"card1", "addr1", "card2", "card3", "card5", "addr2"}:
            continue
        if tx[col].nunique(dropna=True) <= 30:
            encoded = _one_hot(tx[col], train_rows, col)
            for name, column in encoded.items():
                pieces.append(column[:, None])
                names.append(name)
    X = np.concatenate(pieces, axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    product_levels = sorted(product_key.unique())
    product_id = product_key.map({k: i + 1 for i, k in enumerate(product_levels)}).to_numpy(np.int64)
    n_product = len(product_levels)
    account_levels = pd.Series(account_key.unique())
    use_account = (1 + n_product + len(account_levels)) <= max_cohorts
    if use_account:
        account_id = account_key.map({k: i + 1 + n_product for i, k in enumerate(account_levels)}).to_numpy(np.int64)
        n_c = 1 + n_product + len(account_levels)
        parent = np.full(n_c, 0, dtype=np.int64)
        parent[0] = -1
        parent[1:1 + n_product] = 0
        # parent of an account is its product cohort. Accounts can mix products;
        # use the modal product of that account key.
        acc_to_prod = (
            pd.DataFrame({"a": account_id, "p": product_id})
            .groupby("a")["p"].agg(lambda s: int(s.value_counts().index[0]))
        )
        for a, p in acc_to_prod.items():
            parent[int(a)] = int(p)
        cohort = account_id
        cohort_note = "population + product x card type + card1|addr1"
    else:
        parent = np.full(1 + n_product, 0, dtype=np.int64)
        parent[0] = -1
        cohort = product_id
        cohort_note = (
            f"population + product x card type only "
            f"({len(account_levels)} account proxies exceed max_cohorts={max_cohorts})"
        )
    # Keep the account id even if it is not a forecast cohort, for the GRU.
    account_codes, _ = pd.factorize(account_key, sort=False)
    data = FraudData(
        name="ieee",
        X=X,
        y=y,
        t_index=t_index,
        window_labels=labels.astype(np.int64),
        cohort=cohort.astype(np.int64),
        parent=parent.astype(np.int64),
        edges=np.zeros((0, 2), dtype=np.int64),
        edge_t=np.zeros(0, dtype=np.int64),
        lookback=28,
        calendar="daily",
        train_t=train,
        tune_train_t=tune,
        val_t=val,
        test_t=test,
        account=account_codes.astype(np.int64),
        weeks_per_step=1.0 / 7.0,
    )
    data.feature_names = names
    data.cohort_note = cohort_note
    return data


def describe(ds):
    labeled = ds.y >= 0
    fraud = ds.y == 1
    n_train = np.isin(ds.t_index, ds.train_t).sum()
    n_test = np.isin(ds.t_index, ds.test_t).sum()
    return (
        f"{ds.name}: rows={len(ds.y)} features={ds.X.shape[1]} windows={len(ds.window_labels)} "
        f"labeled={int(labeled.sum())} fraud={int(fraud.sum())} "
        f"train_rows={int(n_train)} test_rows={int(n_test)} "
        f"cohorts={len(ds.parent)} lookback={ds.lookback}"
    )
