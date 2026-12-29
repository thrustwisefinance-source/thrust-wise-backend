"""
DCT-MFRFNN and VMD-MFRFNN price forecasting (pure numpy, no new dependencies).

    Nasiri & Ebadzadeh, "Multi-step-ahead stock price prediction using recurrent fuzzy neural
    network and variational mode decomposition", Applied Soft Computing (2023), arXiv:2212.14687
    (MFRFNN itself: Neurocomputing 507 (2022) 292-310).

This is a documented, simplified **MFRFNN-style** implementation - NOT a line-by-line
replication. The paper fixes the pipeline (denoise / decompose -> recurrent fuzzy neural network
-> sum) and its PSO constants, but does not publish every internal choice, so these were made here:

Pre-processing        log price, z-scored with TRAINING statistics only.
DCT-MFRFNN            Orthonormal DCT-II low-pass in a *causal* trailing window (default 32 bars):
                      the highest ``dct_cutoff_percent`` % of coefficients are zeroed and the window
                      is inverse-transformed; the smoothed value at t uses data <= t only. The
                      network gets the smoothed series (and the raw-minus-smoothed residual) as
                      input and forecasts the RAW future.
VMD-MFRFNN            Variational Mode Decomposition (Dragomiretskiy & Zosso ADMM, mirror-extended,
                      ``vmd_modes`` modes, alpha 2000, tau 0). Training: VMD of the TRAINING segment
                      only, one network per mode. Forecasting from an origin: VMD of the trailing
                      128 bars ending at that origin (never of future data); the mode forecasts are
                      summed. Before each decomposition the window is extended by 24 bars with a
                      causal, damped AR(8) extrapolation so VMD's boundary artefacts (mirror
                      extension forces zero slope at the edge) fall beyond the forecast origin -
                      without it the mode forecasts were clearly worse in testing. (The paper decomposes the full series once, which leaks future
                      information into the test set; that is deliberately not reproduced.)
MFRFNN-style network  3 triangular membership functions (rules) on the standardised 5-bar change,
                      2 recurrent sigmoid state units (state of t-1 feeds t) whose weights are
                      optimised by PSO (c1 = c2 = 1.49, inertia 1.1 -> 0.1 as in the paper;
                      deterministic seed per symbol), and a "multi-functional" linear consequent
                      per (rule, state) over the 5 latest differences; consequents are solved by
                      ridge least squares (multi-output = direct multi-step forecasts).
Protocol              Chronological train/test split, targets never cross the split, PSO fitness
                      uses a validation tail inside the training part. Metrics (MAE, RMSE, MAPE,
                      directional accuracy; per horizon and averaged) are computed in PRICE units on
                      evenly spaced test origins, next to a naive "price stays flat" baseline.
                      The live forecast re-uses the models trained on the training segment (no refit).

Forecasts are statistical model output, not investment advice.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import math
import time
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from app.services import cache
from app.services.linear_regression_prediction import forecast_dates

logger = logging.getLogger(__name__)

CALCULATION_VERSION = "dctvmd-1.0.0"
MODEL_NAME = "DCT-MFRFNN, VMD-MFRFNN"
MIN_BARS = 300
LAG = 5  # lagged differences used by the consequents
RULES = 3
STATES = 2
VMD_WINDOW = 128
VMD_EXTENSION = 24  # bars of causal AR extension appended before decomposing a window
MEMO_TTL_SECONDS = 24 * 3600
BATCH_SIZE = 16
MAX_WORKERS = 2


class ForecastError(Exception):
    """A stock could not be modelled (message is client-safe)."""


@dataclass(frozen=True)
class Config:
    horizon: int = 5
    test_fraction: float = 0.2
    evaluation_origins: int = 12
    dct_window: int = 32
    dct_cutoff_percent: float = 85.0
    vmd_modes: int = 4
    vmd_alpha: float = 2000.0
    vmd_max_iter: int = 40
    pso_particles: int = 5
    pso_iterations: int = 5
    ridge: float = 1.0

    def fingerprint(self) -> str:
        raw = json.dumps({"v": CALCULATION_VERSION, **asdict(self)}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# DCT low-pass (causal)
# ---------------------------------------------------------------------------


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix C (C @ x = dct(x, norm='ortho'))."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0, :] /= np.sqrt(2.0)
    return c


def dct_lowpass_filter(window: int, cutoff_percent: float) -> np.ndarray:
    """Last row of C^T diag(mask) C: weights that turn a trailing window into its smoothed
    last value. Keeps n = floor(W * (100 - lambda) / 100) + 1 lowest-frequency coefficients."""
    keep = int(math.floor(window * (100.0 - cutoff_percent) / 100.0)) + 1
    keep = max(1, min(window, keep))
    c = dct_matrix(window)
    mask = np.zeros(window)
    mask[:keep] = 1.0
    return (c.T * mask) @ c[:, -1]  # == (C^T diag(mask) C)[-1, :]


def dct_smooth_causal(x: np.ndarray, window: int, cutoff_percent: float) -> np.ndarray:
    """s_t = DCT low-pass of x[t-W+1..t] evaluated at t (NaN for the first W-1 bars)."""
    f = dct_lowpass_filter(window, cutoff_percent)
    out = np.full(len(x), np.nan)
    if len(x) >= window:
        view = np.lib.stride_tricks.sliding_window_view(x, window)
        out[window - 1:] = view @ f
    return out


# ---------------------------------------------------------------------------
# Variational Mode Decomposition
# ---------------------------------------------------------------------------


def vmd(signal: np.ndarray, K: int, alpha: float = 2000.0, tau: float = 0.0, tol: float = 1e-6,
        max_iter: int = 60) -> np.ndarray:
    """Decompose ``signal`` into K band-limited modes (shape (K, len(signal))), ordered by
    centre frequency (lowest first). Mirror-extended ADMM of Dragomiretskiy & Zosso (2014)."""
    f = np.asarray(signal, dtype=float)
    T = len(f)
    half = T // 2
    fm = np.concatenate([f[:half][::-1], f, f[half:][::-1]])
    Tm = len(fm)
    freqs = (np.arange(1, Tm + 1) / Tm) - 0.5 - 1.0 / Tm
    f_hat = np.fft.fftshift(np.fft.fft(fm))
    f_plus = f_hat.copy()
    f_plus[: Tm // 2] = 0
    u_hat = np.zeros((K, Tm), dtype=complex)
    omega = (0.5 / K) * np.arange(K) + 0.25 / K  # uniform initialisation
    lam = np.zeros(Tm, dtype=complex)
    pos = slice(Tm // 2, Tm)
    for _ in range(max_iter):
        diff = 0.0
        total = u_hat.sum(axis=0)
        for k in range(K):
            total -= u_hat[k]
            new = (f_plus - total - lam / 2.0) / (1.0 + alpha * (freqs - omega[k]) ** 2)
            diff += float(np.sum(np.abs(new - u_hat[k]) ** 2)) / Tm
            u_hat[k] = new
            total += new
            p = np.abs(new[pos]) ** 2
            omega[k] = float(np.dot(freqs[pos], p) / (p.sum() + 1e-300))
        lam = lam + tau * (u_hat.sum(axis=0) - f_plus)
        if diff < tol:
            break
    full = np.zeros((K, Tm), dtype=complex)
    full[:, Tm // 2:] = u_hat[:, Tm // 2:]
    full[:, 1: Tm // 2 + 1] = np.conj(u_hat[:, Tm // 2:][:, ::-1])
    full[:, 0] = np.conj(full[:, -1])
    modes = np.real(np.fft.ifft(np.fft.ifftshift(full, axes=1), axis=1))
    modes = modes[:, Tm // 4: 3 * Tm // 4]
    order = np.argsort(omega)
    return modes[order]


def ar_extend(x: np.ndarray, steps: int, order: int = 8) -> np.ndarray:
    """Causally extend ``x`` by ``steps`` values using an AR(order) model of its differences
    (least squares on the window itself). Moves VMD's boundary artefacts beyond the last real bar."""
    d = np.diff(x)
    if len(d) < order * 3:
        return x
    Xd = np.stack([d[order - j - 1: len(d) - j - 1] for j in range(order)], axis=1)
    yd = d[order:]
    try:
        coef = np.linalg.lstsq(Xd.T @ Xd + 1e-8 * np.eye(order), Xd.T @ yd, rcond=None)[0]
    except np.linalg.LinAlgError:
        return x
    hist = list(d[-order:][::-1])
    out, level = [], float(x[-1])
    for i in range(steps):
        nd = float(np.dot(coef, hist[:order])) * (0.95 ** i)  # damped so the extension cannot run away
        level += nd
        out.append(level)
        hist.insert(0, nd)
    return np.concatenate([x, np.asarray(out)])


# ---------------------------------------------------------------------------
# MFRFNN-style network
# ---------------------------------------------------------------------------


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class Mfrfnn:
    """Fuzzy rules x recurrent states x linear consequents; recurrent weights by PSO."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.theta = np.zeros(STATES * 3)
        self.beta: np.ndarray | None = None

    # -- feature construction ------------------------------------------------
    def _regressors(self, x: np.ndarray, aux: np.ndarray):
        """-> R (T, 1+LAG+1) scaled regressors, m (T,) fuzzy driver (raw)."""
        d = np.diff(x, prepend=x[0])
        cols = [np.ones(len(x))]
        for j in range(LAG):
            cols.append(np.concatenate([np.zeros(j), d[: len(d) - j]]) if j else d)
        cols.append(aux)
        R = np.stack(cols, axis=1)
        m = x - np.concatenate([np.full(LAG, x[0]), x[:-LAG]])
        return R, m

    def _memberships(self, m: np.ndarray) -> np.ndarray:
        mt = np.clip(m / self.sd_m, -6, 6)
        return np.stack([np.interp(mt, self.centres, np.eye(RULES)[k]) for k in range(RULES)], axis=1), mt

    @staticmethod
    def _states(mt: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Recurrent state units for P particles: theta (P, STATES*3) -> (P, T, STATES)."""
        P = theta.shape[0]
        T = len(mt)
        th = theta.reshape(P, STATES, 3)
        s = np.full((P, STATES), 0.5)
        out = np.empty((P, T, STATES))
        wx, ws, b = th[:, :, 0], th[:, :, 1], th[:, :, 2]
        drive = wx[:, :, None] * mt[None, None, :] + b[:, :, None]  # (P, STATES, T)
        buf = np.empty_like(s)
        with np.errstate(over="ignore"):
            for t in range(T):
                np.multiply(ws, s, out=buf)
                buf += drive[:, :, t]
                np.negative(buf, out=buf)
                np.exp(buf, out=buf)
                buf += 1.0
                np.divide(1.0, buf, out=s)
                out[:, t, :] = s
        return out

    @staticmethod
    def _phi(R: np.ndarray, M: np.ndarray, A: np.ndarray) -> np.ndarray:
        """(T,reg) x (T,rules) x (P,T,states) -> (P, T, rules*states*reg)."""
        P, T, _ = A.shape
        full = M[None, :, :, None, None] * A[:, :, None, :, None] * R[None, :, None, None, :]
        return full.reshape(P, T, -1)

    def _ridge(self, Phi: np.ndarray, Y: np.ndarray) -> np.ndarray:
        D = Phi.shape[-1]
        gram = np.matmul(Phi.transpose(0, 2, 1), Phi) + self.cfg.ridge * np.eye(D)
        rhs = np.matmul(Phi.transpose(0, 2, 1), Y[None])
        return np.linalg.solve(gram, rhs)

    # -- training ------------------------------------------------------------
    def fit(self, x: np.ndarray, aux: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> None:
        """x: input series (T,), Y: (T,H) targets (future - x[t]), rows: usable training rows."""
        cfg = self.cfg
        R, m = self._regressors(x, aux)
        fit_idx = rows[rows >= LAG + 1]
        if len(fit_idx) < 60:
            raise ForecastError("Too few training rows for the network.")
        self.sd_m = float(np.std(m[fit_idx])) or 1.0
        sd = np.std(R[fit_idx], axis=0)
        sd[0] = 1.0
        self.reg_scale = np.where(sd > 1e-12, sd, 1.0)
        R = R / self.reg_scale
        mt0 = np.clip(m / self.sd_m, -6, 6)
        self.centres = np.quantile(mt0[fit_idx], [0.1, 0.5, 0.9])
        self.centres = np.maximum.accumulate(self.centres + np.arange(RULES) * 1e-6)
        M, mt = self._memberships(m)
        cut = int(len(fit_idx) * 0.75)
        tr_i, va_i = fit_idx[:cut], fit_idx[cut + cfg.horizon:]
        if len(va_i) < 10:
            tr_i, va_i = fit_idx, fit_idx[-10:]

        P = cfg.pso_particles
        pos = self.rng.uniform(-2.5, 2.5, (P, STATES * 3))
        vel = np.zeros_like(pos)
        pbest, pbest_f = pos.copy(), np.full(P, np.inf)
        gbest, gbest_f = pos[0].copy(), np.inf
        c1 = c2 = 1.49
        for it in range(cfg.pso_iterations):
            A = self._states(mt, pos)
            Phi = self._phi(R, M, A)
            beta = self._ridge(Phi[:, tr_i, :], Y[tr_i])
            err = np.matmul(Phi[:, va_i, :], beta) - Y[va_i][None]
            fit = np.mean(err ** 2, axis=(1, 2))
            fit = np.where(np.isfinite(fit), fit, np.inf)
            better = fit < pbest_f
            pbest[better], pbest_f[better] = pos[better], fit[better]
            j = int(np.argmin(pbest_f))
            if pbest_f[j] < gbest_f:
                gbest, gbest_f = pbest[j].copy(), float(pbest_f[j])
            w = 1.1 - (1.0 - 0.1) * it / max(cfg.pso_iterations - 1, 1)
            r1, r2 = self.rng.random(pos.shape), self.rng.random(pos.shape)
            vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
            pos = np.clip(pos + np.clip(vel, -1.5, 1.5), -4.0, 4.0)
        self.theta = gbest
        A = self._states(mt, gbest[None])
        Phi = self._phi(R, M, A)
        self.beta = self._ridge(Phi[:, fit_idx, :], Y[fit_idx])[0]
        self.val_mse = gbest_f

    # -- inference -------------------------------------------------------------
    def predict(self, x: np.ndarray, aux: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """-> (len(rows), H) predicted (future - x[t])."""
        R, m = self._regressors(x, aux)
        R = R / self.reg_scale
        M, mt = self._memberships(m)
        A = self._states(mt, self.theta[None])
        Phi = self._phi(R, M, A)[0]
        return Phi[rows] @ self.beta


# ---------------------------------------------------------------------------
# Per-stock forecasting
# ---------------------------------------------------------------------------


def _targets(series: np.ndarray, anchor: np.ndarray, horizon: int) -> np.ndarray:
    """Y[t, h] = series[t+1+h] - anchor[t]; NaN where the future is not available."""
    n = len(series)
    Y = np.full((n, horizon), np.nan)
    for h in range(horizon):
        Y[: n - 1 - h, h] = series[1 + h:] - anchor[: n - 1 - h]
    return Y


def _metrics(actual: np.ndarray, pred: np.ndarray, base: np.ndarray, last: np.ndarray) -> dict:
    """actual/pred/base: (origins, H) prices; last: (origins,) price at the origin."""
    err = pred - actual
    mae_h = np.mean(np.abs(err), axis=0)
    rmse_h = np.sqrt(np.mean(err ** 2, axis=0))
    base_rmse_h = np.sqrt(np.mean((base - actual) ** 2, axis=0))
    da_h = []
    for h in range(actual.shape[1]):
        move = np.sign(actual[:, h] - last)
        ok = move != 0
        da_h.append(float(np.mean(np.sign(pred[ok, h] - last[ok]) == move[ok]) * 100) if ok.any() else None)
    mape = float(np.mean(np.abs(err) / np.abs(actual)) * 100)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    base_rmse = float(np.sqrt(np.mean((base - actual) ** 2)))
    das = [d for d in da_h if d is not None]
    return {
        "mae": float(np.mean(np.abs(err))), "rmse": rmse, "mape": mape,
        "directional_accuracy": float(np.mean(das)) if das else None,
        "baseline_rmse": base_rmse,
        "rmse_improvement_pct": float((1 - rmse / base_rmse) * 100) if base_rmse > 0 else None,
        "horizon_metrics": [
            {"step": h + 1, "mae": float(mae_h[h]), "rmse": float(rmse_h[h]),
             "baseline_rmse": float(base_rmse_h[h]), "directional_accuracy": da_h[h]}
            for h in range(actual.shape[1])
        ],
    }


def _method_result(prices: np.ndarray, z_pred_eval: np.ndarray, z_fore: np.ndarray, origins: np.ndarray,
                   mu: float, sd: float, horizon: int, dates, last_price: float, n_train: int, n_test: int) -> dict:
    to_price = lambda z: np.exp(mu + sd * z)  # noqa: E731
    pred = to_price(z_pred_eval)
    actual = np.stack([prices[origins + 1 + h] for h in range(horizon)], axis=1)
    last = prices[origins]
    base = np.repeat(last[:, None], horizon, axis=1)
    m = _metrics(actual, pred, base, last)
    m.update(evaluation_origins=int(len(origins)), train_observations=int(n_train), test_observations=int(n_test))
    fore = to_price(z_fore)
    return {
        "status": "ok", "error": None, "metrics": m,
        "predictions": [
            {"step": h + 1, "date": dates[h].date().isoformat(), "predicted_price": float(fore[h]),
             "predicted_change_pct": float((fore[h] / last_price - 1) * 100)}
            for h in range(horizon)
        ],
    }


def forecast_stock(symbol: str, closes: pd.Series, cfg: Config) -> dict:
    """Both methods for one stock. Raises ForecastError when the stock cannot be modelled at all;
    a failure of a single method is reported inside that method's result."""
    s = pd.to_numeric(closes, errors="coerce").dropna()
    s = s[s > 0]
    if len(s) < MIN_BARS:
        raise ForecastError(f"Only {len(s)} daily bars available; at least {MIN_BARS} are required.")
    prices = s.to_numpy(dtype=float)
    n, H = len(prices), cfg.horizon
    n_test = int(n * cfg.test_fraction)
    n_train = n - n_test
    if n_test < H + 5:
        raise ForecastError("The test segment is too short for the requested horizon.")
    lp = np.log(prices)
    mu, sd = float(lp[:n_train].mean()), float(lp[:n_train].std())
    if not np.isfinite(sd) or sd < 1e-9:
        raise ForecastError("The price series is flat; nothing to model.")
    z = (lp - mu) / sd
    seed = zlib.crc32(symbol.encode())
    origins = np.unique(np.linspace(n_train - 1, n - 1 - H, cfg.evaluation_origins).round().astype(int))
    dates = forecast_dates(s.index[-1], H)
    last_price = float(prices[-1])
    t_end = n_train - 1 - H  # last row whose targets stay inside the training segment
    out: dict = {"last_close": last_price, "last_date": s.index[-1].date().isoformat()}

    def run_dct() -> dict:
        w = cfg.dct_window
        sm = dct_smooth_causal(z, w, cfg.dct_cutoff_percent)
        valid0 = w - 1
        x = np.where(np.isnan(sm), z, sm)
        aux = z - x
        Y = _targets(z, x, H)
        rows = np.arange(valid0 + LAG + 1, t_end + 1)
        net = Mfrfnn(cfg, seed)
        net.fit(x, aux, Y, rows)
        allrows = np.concatenate([origins, [n - 1]])
        dz = net.predict(x, aux, allrows)
        zhat = x[allrows][:, None] + dz
        return _method_result(prices, zhat[:-1], zhat[-1], origins, mu, sd, H, dates, last_price, n_train, n_test)

    def run_vmd() -> dict:
        K = cfg.vmd_modes
        ext_train = ar_extend(z[:n_train], VMD_EXTENSION)
        imfs = vmd(ext_train, K, cfg.vmd_alpha, max_iter=cfg.vmd_max_iter)[:, :n_train]
        nets = []
        for k in range(K):
            xk = imfs[k]
            Yk = _targets(xk, xk, H)
            rows = np.arange(LAG + 1, n_train - 1 - H + 1)
            net = Mfrfnn(cfg, seed + 7919 * (k + 1))
            net.fit(xk, np.zeros(len(xk)), Yk, rows)
            nets.append(net)

        def from_origin(o: int) -> np.ndarray:
            win = z[max(0, o - VMD_WINDOW + 1): o + 1]
            ext = ar_extend(win, VMD_EXTENSION)
            modes = vmd(ext, K, cfg.vmd_alpha, max_iter=cfg.vmd_max_iter)[:, : len(win)]
            last_row = np.array([len(win) - 1])
            resid = float(win[-1] - modes[:, -1].sum())  # remove endpoint reconstruction error
            zh = np.full(H, resid)
            for k in range(K):
                zh = zh + modes[k, -1] + nets[k].predict(modes[k], np.zeros(len(win)), last_row)[0]
            return zh

        zhat = np.stack([from_origin(int(o)) for o in origins])
        zfore = from_origin(n - 1)
        return _method_result(prices, zhat, zfore, origins, mu, sd, H, dates, last_price, n_train, n_test)

    for key, fn in (("dct_mfrfnn", run_dct), ("vmd_mfrfnn", run_vmd)):
        try:
            out[key] = fn()
        except Exception as exc:  # noqa: BLE001 - one method failing must not hide the other
            logger.warning("%s failed for %s", key, symbol, exc_info=True)
            msg = str(exc) if isinstance(exc, ForecastError) else f"Model could not be fitted ({type(exc).__name__})."
            out[key] = {"status": "failed", "error": msg, "predictions": [], "metrics": None}
    if out["dct_mfrfnn"]["status"] != "ok" and out["vmd_mfrfnn"]["status"] != "ok":
        raise ForecastError("; ".join(f"{k}: {out[k]['error']}" for k in ("dct_mfrfnn", "vmd_mfrfnn")))
    return out


# ---------------------------------------------------------------------------
# Universe orchestration: batching, time budget, per-symbol memo
# ---------------------------------------------------------------------------

_memo: "OrderedDict[str, dict]" = OrderedDict()  # in-process fallback when Redis is unavailable
MEMO_MAX = 800
# One whole-universe run at a time per process: the work is CPU-bound and Railway instances are small.
_global_run = asyncio.Semaphore(1)


def _memo_key(symbol: str, last_date: str, cfg: Config) -> str:
    return f"tw:v1:dctvmd:{symbol}:{last_date}:{cfg.fingerprint()}"


async def _memo_get(key: str) -> dict | None:
    hit = _memo.get(key)
    if hit is not None:
        _memo.move_to_end(key)
        return hit
    try:
        value = await cache.get_json(key)
    except Exception:  # noqa: BLE001
        value = None
    return value if isinstance(value, dict) else None


async def _memo_set(key: str, value: dict) -> None:
    _memo[key] = value
    _memo.move_to_end(key)
    while len(_memo) > MEMO_MAX:
        _memo.popitem(last=False)
    try:
        await cache.set_json(key, value, ttl=MEMO_TTL_SECONDS)
    except Exception:  # noqa: BLE001
        pass


async def forecast_universe(
    series_by_symbol: dict[str, pd.Series],
    meta: dict[str, dict],
    cfg: Config,
    *,
    time_budget_seconds: float,
    use_cache: bool = True,
) -> dict:
    """Run both methods for every stock. Failures are isolated per stock; work is done in small
    batches on worker threads (event loop stays free) and stops when the time budget is used up -
    already-finished stocks are memoised so a repeat call continues where this one stopped."""
    started = time.monotonic()
    symbols = list(series_by_symbol)
    results: list[dict] = []
    failures: list[dict] = []
    pending: list[str] = []
    cache_hits = 0
    sem = asyncio.Semaphore(MAX_WORKERS)

    async def one(sym: str) -> tuple[str, dict | None, str | None, bool]:
        closes = series_by_symbol[sym]
        last_date = closes.index[-1].date().isoformat() if len(closes) else "none"
        key = _memo_key(sym, last_date, cfg)
        if use_cache:
            hit = await _memo_get(key)
            if hit is not None:
                return sym, hit, None, True
        async with sem:
            try:
                res = await asyncio.to_thread(forecast_stock, sym, closes, cfg)
            except ForecastError as exc:
                return sym, None, str(exc), False
            except Exception as exc:  # noqa: BLE001
                logger.exception("DCT/VMD forecast crashed for %s", sym)
                return sym, None, f"Unexpected error ({type(exc).__name__}).", False
        if use_cache:
            await _memo_set(key, res)
        return sym, res, None, False

    async with _global_run:
        for i in range(0, len(symbols), BATCH_SIZE):
            if time.monotonic() - started >= time_budget_seconds:
                pending = symbols[i:]
                break
            for sym, res, err, hit in await asyncio.gather(*(one(s) for s in symbols[i: i + BATCH_SIZE])):
                if res is not None:
                    cache_hits += int(hit)
                    m = meta.get(sym, {})
                    results.append({"symbol": sym, "company_name": m.get("name"), "sector": m.get("sector"), **res})
                else:
                    failures.append({"symbol": sym, "reason": err})
            await asyncio.sleep(0)  # yield to other requests between batches
    return {
        "results": results, "failures": failures, "pending": pending, "cache_hits": cache_hits,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def utc_today() -> datetime.date:
    return datetime.datetime.now(datetime.timezone.utc).date()
