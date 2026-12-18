"""AUPRC and recall at 1% false positive rate."""

import numpy as np
from sklearn.metrics import average_precision_score


def auprc(y, score):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, score))


def recall_at_fpr(y, score, target=0.01):
    """Recall at a false positive rate of `target`.

    Ties are broken at random in expectation, so the achieved FPR is the
    requested one rather than whatever a hard threshold does under ties.
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    neg = score[y == 0]
    pos = score[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    order = np.argsort(-neg, kind="mergesort")
    neg_sorted = neg[order]
    # Number of negatives that should be flagged.
    budget = target * len(neg)
    if budget <= 0:
        return 0.0
    # Walk from the highest score. `cut` is the smallest score that is
    # still inside the budget once ties are taken into account.
    above = 0
    idx = 0
    while idx < len(neg_sorted):
        value = neg_sorted[idx]
        j = idx
        while j < len(neg_sorted) and neg_sorted[j] == value:
            j += 1
        take = j - idx
        if above + take < budget or j == len(neg_sorted):
            if above + take <= budget:
                above += take
                idx = j
                continue
        # This tie group straddles the budget, or we have to stop here.
        need = budget - above
        frac = 0.0 if take == 0 else np.clip(need / take, 0.0, 1.0)
        tp = np.sum(pos > value) + frac * np.sum(pos == value)
        return float(tp / len(pos))
    return float(np.mean(pos >= neg_sorted[-1])) if len(neg_sorted) else float("nan")


def paired_bootstrap_auprc(y, score_a, score_b, n_boot=1000, seed=0):
    """Paired bootstrap of AUPRC(score_a) - AUPRC(score_b) over observations."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if y[ix].min() == y[ix].max():
            continue
        diffs.append(auprc(y[ix], score_a[ix]) - auprc(y[ix], score_b[ix]))
    diffs = np.asarray(diffs, dtype=np.float64)
    if len(diffs) == 0:
        return float("nan"), float("nan")
    # Two-sided p-value against a difference of zero.
    p = 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return float(np.mean(diffs)), float(min(p, 1.0))
