"""
Core library for the replication of Bianchi, Büchner & Tamoni (2021, RFS)
"Bond Risk Premiums with Machine Learning" and its corrigendum.

Everything here is causal: a forecast made at month t only uses data
available at t. Two timing conventions are implemented:
  * 'corrected' : train on (X_s, y_s) with s <= t-12, i.e. only 12-month
                  returns that have been REALISED by t (corrigendum timing);
  * 'original'  : train on s <= t-1, which uses returns realised up to
                  t+11 (the look-ahead in the originally published paper).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

MATS = [2, 3, 4, 5, 7, 10]            # bond maturities (years) as in the paper
GROUP_NAMES = {1: "Output & income", 2: "Labour market", 3: "Housing",
               4: "Consumption, orders & inventories", 5: "Money & credit",
               6: "Interest & exchange rates", 7: "Prices", 8: "Stock market"}


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
def load_liu_wu(path: str) -> pd.DataFrame:
    """Liu & Wu (2021) zero-coupon yields, continuously compounded, decimals.
    Columns = maturity in months (1..120). Index = monthly Period."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex([pd.Period(f"{d // 100}-{d % 100:02d}", "M") for d in df.index])
    df.columns = [int(c[1:]) for c in df.columns]
    return df / 100.0


def load_gsw(path: str) -> pd.DataFrame:
    """Gürkaynak–Sack–Wright month-end zero yields (1..10y), decimals, columns in months."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="M")
    df.columns = [12 * int(c[-2:]) for c in df.columns]
    return df / 100.0


def load_boe(path: str) -> pd.DataFrame:
    """Bank of England nominal government liability (gilt) spot curve, month-end, 1..10y, decimals."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="M")
    df.columns = [12 * int(c[1:]) for c in df.columns]
    return df / 100.0


def yield_curve_data(Y: pd.DataFrame):
    """From zero yields (months as columns) build annual forward rates f(1..10),
    12-month log excess returns rx(n) for n in MATS, and the 1-year yield.
    rx(n)_t = p(n-1)_{t+12} - p(n)_t - y(1)_t is indexed at the FORECAST date t."""
    yr = pd.DataFrame({n: Y[12 * n] for n in range(1, 11)})          # yields by year
    p = -yr.mul(yr.columns, axis=1)                                     # log prices
    fwd = pd.DataFrame({1: yr[1]}, index=yr.index)
    for n in range(2, 11):
        fwd[n] = p[n - 1] - p[n]
    rx = pd.DataFrame({n: p[n - 1].shift(-12) - p[n] - yr[1] for n in MATS})
    fwd.columns = [f"f{n}" for n in fwd.columns]
    return fwd, rx, yr[1]


def cohort_monthly_excess_returns(Y: pd.DataFrame) -> np.ndarray:
    """Monthly log excess returns of a 12-month position opened at t in an
    n-year zero, financed with the 1-year zero bought at t.
    Returns array R[t, k, j]: month t+k+1 return (k=0..11) for maturity MATS[j].
    Summing over k gives exactly rx(n)_t. Needs monthly maturities (Liu–Wu)."""
    T = len(Y)
    lp = -(Y.values * np.array(Y.columns)[None, :] / 12.0)            # log price by month-maturity
    lpd = {m: lp[:, i] for i, m in enumerate(Y.columns)}
    zero = np.zeros(T)
    R = np.full((T, 12, len(MATS)), np.nan)
    for j, n in enumerate(MATS):
        for k in range(12):
            m_prev, m_now = 12 * n - k, 12 * n - k - 1                 # remaining months
            f_prev, f_now = 12 - k, 11 - k
            bond = np.roll(lpd[m_now], -(k + 1)) - np.roll(lpd[m_prev], -k)
            fin_now = lpd[f_now] if f_now > 0 else zero
            fin = np.roll(fin_now, -(k + 1)) - np.roll(lpd[f_prev], -k)
            r = bond - fin
            r[T - (k + 1):] = np.nan
            R[:, k, j] = r
    return R


def load_fred_md(path: str, appendix_path: str):
    """FRED-MD with McCracken–Ng stationarity transforms (tcodes from the file)
    and the 8 economic groups used for 'group ensembling'."""
    raw = pd.read_csv(path)
    tcode = raw.iloc[0, 1:].astype(int)
    df = raw.iloc[1:].copy()
    df["sasdate"] = pd.to_datetime(df["sasdate"], format="%m/%d/%Y")
    df = df.dropna(subset=["sasdate"]).set_index("sasdate").astype(float)
    df.index = df.index.to_period("M")

    def tr(x, c):
        if c == 1: return x
        if c == 2: return x.diff()
        if c == 3: return x.diff().diff()
        if c == 4: return np.log(x)
        if c == 5: return np.log(x).diff()
        if c == 6: return np.log(x).diff().diff()
        if c == 7: return (x / x.shift(1) - 1).diff()
        raise ValueError(c)
    out = pd.DataFrame({c: tr(df[c], tcode[c]) for c in df.columns})
    app = pd.read_csv(appendix_path, encoding="latin1")
    gmap = dict(zip(app["fred"].str.strip(), app["group"]))
    gmap.setdefault("IPB51222S", 1)                                    # IP: residential utilities -> output
    groups = pd.Series({c: int(gmap.get(c, 0)) for c in out.columns})
    return out, groups, tcode


# ----------------------------------------------------------------------------
# 2. EVALUATION
# ----------------------------------------------------------------------------
def newey_west_tstat(x: np.ndarray, lags: int = 12):
    """HAC (Bartlett) t-statistic for the mean of x."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x); mu = x.mean(); e = x - mu
    s = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        s += 2 * w * (e[L:] @ e[:-L]) / n
    se = np.sqrt(s / n)
    return mu / se, n


def r2_oos(y, f, bench):
    m = ~(np.isnan(y) | np.isnan(f) | np.isnan(bench))
    return 1 - np.sum((y[m] - f[m]) ** 2) / np.sum((y[m] - bench[m]) ** 2)


def clark_west_p(y, f, bench, lags=12):
    """One-sided Clark–West (2007) MSPE-adjusted test vs the historical mean,
    HAC with 12 lags because 12-month returns overlap (as in the authors' code)."""
    m = ~(np.isnan(y) | np.isnan(f) | np.isnan(bench))
    fcw = (y[m] - bench[m]) ** 2 - (y[m] - f[m]) ** 2 + (bench[m] - f[m]) ** 2
    t, n = newey_west_tstat(fcw, lags)
    return 1 - stats.t.cdf(t, n - 1)


def historical_mean_benchmark(rx: pd.DataFrame, dates, lag: int = 12) -> np.ndarray:
    """Expanding mean of returns realised by t (y_s, s <= t-lag): the paper's
    benchmark ('expectations hypothesis')."""
    out = np.full((len(dates), rx.shape[1]), np.nan)
    for i, t in enumerate(dates):
        out[i] = rx.loc[:t - lag].mean().values
    return out


# ----------------------------------------------------------------------------
# 3. ECONOMIC VALUE (paper Section 5 / corrigendum Table R3)
# ----------------------------------------------------------------------------
def tv_covariance(errors: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Thornton–Valente exponentially weighted covariance of past forecast
    errors (rows oldest -> newest). Weights alpha*exp(-alpha*l)."""
    E = errors[~np.isnan(errors).any(axis=1)]
    L = len(E)
    w = alpha * np.exp(-alpha * np.arange(L))[::-1]
    w = w / w.sum()
    return (E * w[:, None]).T @ E


def mv_allocation(fc: np.ndarray, y: np.ndarray, dates, cols, gamma=5.0,
                  wmin=-1.0, wmax=2.0, alpha=0.05, min_hist=60):
    """Mean-variance weights w_t = Sigma^-1 E[xr]/gamma using forecast errors
    REALISED by t (s <= t-12) for Sigma. Returns weights and realised utility."""
    T = len(dates); k = len(cols)
    W = np.full((T, k), np.nan); U = np.full(T, np.nan); S = np.full((T, k, k), np.nan)
    err = y[:, cols] - fc[:, cols]
    for i in range(T):
        past = err[: max(0, i - 11)]                 # errors of forecasts made at s <= t-12
        if np.sum(~np.isnan(past).any(axis=1)) < min_hist:
            continue
        Sig = tv_covariance(past, alpha)
        w = np.linalg.solve(Sig, fc[i, cols]) / gamma if k > 1 else fc[i, cols] / (gamma * Sig[0, 0])
        w = np.clip(w, wmin, wmax)
        W[i] = w; S[i] = Sig
        if not np.isnan(y[i, cols]).any():
            U[i] = w @ y[i, cols] - 0.5 * gamma * w @ Sig @ w
    return W, U, S


def cer_gain(U_model, U_bench, lags=12):
    """Certainty-equivalent gain (annual %, returns are 12-month) and one-sided
    Diebold–Mariano p-value with HAC(12)."""
    d = U_model - U_bench
    d = d[~np.isnan(d)]
    t, n = newey_west_tstat(d, lags)
    return 100 * d.mean(), 1 - stats.t.cdf(t, n - 1)


# ----------------------------------------------------------------------------
# 4. TRADING STRATEGY (extension): 12 staggered cohorts -> monthly P&L
# ----------------------------------------------------------------------------
def cohort_strategy(W: np.ndarray, Rc: np.ndarray, start: int, end: int, cost_bp=0.0):
    """W[t, j]: weight on maturity j chosen at month t for a 12-month holding.
    Each month 1/12 of capital starts a new cohort (Jegadeesh–Titman style),
    so the strategy is investable at monthly frequency without overlap issues.
    Rc[t, k, j] = month t+k+1 excess return of cohort t. Returns monthly excess
    returns (net of costs) for months start+1 .. end+12 where full, and turnover."""
    T, K, J = Rc.shape
    months = range(start + 12, end + 1)              # months with 12 live cohorts
    rets, turn = [], []
    for m in months:                                  # return earned in month m+1
        r = 0.0
        for k in range(12):
            c = m - k
            r += np.nansum(W[c] * Rc[c, k]) / 12.0
        new, old = W[m], W[m - 12]
        tv = np.nansum(np.abs(new - old)) / 12.0
        rets.append(r - tv * cost_bp / 1e4)
        turn.append(tv)
    return np.array(rets), np.array(turn)


def perf_stats(r: np.ndarray, rf_excess=True, periods=12):
    r = r[~np.isnan(r)]
    mu, sd = r.mean() * periods, r.std(ddof=1) * np.sqrt(periods)
    wealth = np.exp(np.cumsum(r))                     # log returns
    dd = wealth / np.maximum.accumulate(wealth) - 1
    return {"Ann. mean (%)": 100 * mu, "Ann. vol (%)": 100 * sd,
            "Sharpe": mu / sd if sd > 0 else np.nan, "Max drawdown (%)": 100 * dd.min()}


def stationary_bootstrap_sharpe_diff(a, b, n_boot=2000, block=12, seed=0):
    """Politis–Romano stationary bootstrap p-value for Sharpe(a) - Sharpe(b) > 0."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b); n = len(a)
    sh = lambda x: x.mean() / x.std(ddof=1)
    obs = sh(a) - sh(b)
    p = 1.0 / block; diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.empty(n, int); idx[0] = rng.integers(n)
        for t in range(1, n):
            idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
        diffs[i] = sh(a[idx]) - sh(b[idx])
    return obs * np.sqrt(12), np.mean(diffs - diffs.mean() >= obs)
