"""Distribution forecaster, Eq. (4).

Heads are shared across cohorts and features. Because of that sharing,
each median series and each log-scale series is standardized by its own
training-window mean and standard deviation before it enters the network.
Predictions are mapped back to the original units. The paper does not
spell out this standardization; without it a single set of weights cannot
fit features whose medians live on different scales. The loss below is
the Huber loss on the standardized targets.

The frequency branch is two linear maps on a two-level orthonormal Haar
transform of the lookback. The time branch is an MLP with one hidden
layer of 64 ReLU units, reading the raw history and two calendar covariates.
"""

import math

import numpy as np

from .common import FORECAST_EPOCHS, FORECAST_LR, HIDDEN, HUBER_DELTA, TTU_DELTA, TTU_LR
from .optim import Adam


def haar_two_level(x):
    """Orthonormal two-level Haar DWT along axis 1.

    x: (B, L, C), L divisible by 4.
    Returns low-frequency coefficients (B, L/4, C) and high-frequency
    coefficients (B, 3L/4, C) = concat(detail level 2, detail level 1).
    """
    s = math.sqrt(2.0)
    a1 = (x[:, 0::2] + x[:, 1::2]) / s
    d1 = (x[:, 0::2] - x[:, 1::2]) / s
    a2 = (a1[:, 0::2] + a1[:, 1::2]) / s
    d2 = (a1[:, 0::2] - a1[:, 1::2]) / s
    hi = np.concatenate([d2, d1], axis=1)
    return a2, hi


def haar_two_level_backward(x_shape, g_lo, g_hi):
    b, length, channels = x_shape
    s = math.sqrt(2.0)
    n2 = length // 4
    g_d2 = g_hi[:, :n2]
    g_d1 = g_hi[:, n2:]
    g_a1 = np.empty((b, length // 2, channels), dtype=g_lo.dtype)
    g_a1[:, 0::2] = (g_lo + g_d2) / s
    g_a1[:, 1::2] = (g_lo - g_d2) / s
    g_x = np.empty(x_shape, dtype=g_lo.dtype)
    g_x[:, 0::2] = (g_a1 + g_d1) / s
    g_x[:, 1::2] = (g_a1 - g_d1) / s
    return g_x


def _init_linear(in_dim, out_dim, rng, relu):
    std = math.sqrt((2.0 if relu else 1.0) / in_dim)
    w = rng.normal(0.0, std, size=(in_dim, out_dim)).astype(np.float64)
    b = np.zeros(out_dim, dtype=np.float64)
    return w, b


def _linear_backward(x, w, g):
    return g @ w.T, x.T @ g, g.sum(axis=0)


class DistributionForecaster:
    def __init__(self, lookback, cal_dim, hidden=HIDDEN, use_frequency=True, seed=0):
        if lookback % 4 != 0:
            raise ValueError("lookback must be divisible by 4 for a two-level Haar transform")
        self.lookback = lookback
        self.cal_dim = cal_dim
        self.use_frequency = use_frequency
        rng = np.random.default_rng(seed)
        self.params = {}
        if use_frequency:
            n_lo = (lookback // 4) * 2
            n_hi = (lookback // 2 + lookback // 4) * 2
            self.params["W_lo"], self.params["b_lo"] = _init_linear(n_lo, 2, rng, False)
            self.params["W_hi"], self.params["b_hi"] = _init_linear(n_hi, 2, rng, False)
        in_t = lookback * 2 + cal_dim
        self.params["W1"], self.params["b1"] = _init_linear(in_t, hidden, rng, True)
        self.params["W2"], self.params["b2"] = _init_linear(hidden, 2, rng, False)
        self._names = list(self.params)

    def n_parameters(self):
        return int(sum(p.size for p in self.params.values()))

    def param_list(self):
        return [self.params[name] for name in self._names]

    def forward(self, hist, cal):
        """hist (B, L, 2), cal (B, cal_dim) -> prediction (B, 2), cache."""
        batch, length, _ = hist.shape
        flat = np.concatenate([hist.reshape(batch, length * 2), cal], axis=1)
        z1 = flat @ self.params["W1"] + self.params["b1"]
        mask = z1 > 0
        h = z1 * mask
        pred = h @ self.params["W2"] + self.params["b2"]
        cache = {"hist": hist, "flat": flat, "mask": mask, "h": h}
        if self.use_frequency:
            lo, hi = haar_two_level(hist)
            lo_f = lo.reshape(batch, -1)
            hi_f = hi.reshape(batch, -1)
            pred = pred + lo_f @ self.params["W_lo"] + self.params["b_lo"]
            pred = pred + hi_f @ self.params["W_hi"] + self.params["b_hi"]
            cache.update(lo=lo, hi=hi, lo_f=lo_f, hi_f=hi_f)
        return pred, cache

    def backward(self, cache, g_pred):
        grads = {}
        g_h, g_w2, g_b2 = _linear_backward(cache["h"], self.params["W2"], g_pred)
        grads["W2"] = g_w2
        grads["b2"] = g_b2
        g_flat, g_w1, g_b1 = _linear_backward(cache["flat"], self.params["W1"], g_h * cache["mask"])
        grads["W1"] = g_w1
        grads["b1"] = g_b1
        length = self.lookback
        g_hist = g_flat[:, : length * 2].reshape(cache["hist"].shape)
        if self.use_frequency:
            g_lo_f, g_wlo, g_blo = _linear_backward(cache["lo_f"], self.params["W_lo"], g_pred)
            g_hi_f, g_whi, g_bhi = _linear_backward(cache["hi_f"], self.params["W_hi"], g_pred)
            grads["W_lo"] = g_wlo
            grads["b_lo"] = g_blo
            grads["W_hi"] = g_whi
            grads["b_hi"] = g_bhi
            g_hist = g_hist + haar_two_level_backward(
                cache["hist"].shape,
                g_lo_f.reshape(cache["lo"].shape),
                g_hi_f.reshape(cache["hi"].shape),
            )
        return [grads[name] for name in self._names]

    def fit(self, hist, cal, target, active, epochs=FORECAST_EPOCHS, lr=FORECAST_LR,
            delta=HUBER_DELTA, scale_loss=True):
        opt = Adam(self.param_list(), lr=lr)
        last = None
        for _ in range(epochs):
            pred, cache = self.forward(hist, cal)
            loss, g_pred = huber_grad(pred, target, delta, active, scale_loss=scale_loss)
            opt.step(self.param_list(), self.backward(cache, g_pred))
            last = loss
        return last

    def sgd_step(self, hist, cal, target, active, lr=TTU_LR, delta=TTU_DELTA, scale_loss=True):
        """One plain gradient step. Used for the test-time update."""
        pred, cache = self.forward(hist, cal)
        loss, g_pred = huber_grad(pred, target, delta, active, scale_loss=scale_loss)
        for p, g in zip(self.param_list(), self.backward(cache, g_pred)):
            p -= lr * g
        return loss


def huber_grad(pred, target, delta, active, scale_loss=True):
    """Mean Huber loss and its gradient w.r.t. pred.

    active: (B,) bool. Inactive series contribute neither to the loss nor
    to the gradient. If scale_loss is false, the log-scale coordinate is
    ignored (ablation "w/o scale forecast").
    """
    err = pred - target
    abs_err = np.abs(err)
    quad = abs_err <= delta
    loss_el = np.where(quad, 0.5 * err * err, delta * (abs_err - 0.5 * delta))
    grad = np.where(quad, err, delta * np.sign(err))
    mask = np.ones_like(pred, dtype=bool)
    if active is not None:
        mask &= active[:, None]
    if not scale_loss:
        mask[:, 1] = False
    loss_el = np.where(mask, loss_el, 0.0)
    grad = np.where(mask, grad, 0.0)
    denom = max(int(mask.sum()), 1)
    return float(loss_el.sum() / denom), grad / denom
