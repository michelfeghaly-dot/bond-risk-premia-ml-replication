"""
Recursive out-of-sample forecasting engine (expanding window).
"""
from __future__ import annotations
import os, time, json
import numpy as np
import pandas as pd
import bbt_core as B
import bbt_models as M

OOS_START, REPL_END, EXT_END = pd.Period("1989-01", "M"), pd.Period("2017-12", "M"), pd.Period("2024-12", "M")
SAMPLE_START = pd.Period("1971-08", "M")
DROP_MACRO = ["ACOGNO", "TWEXAFEGSMTHx", "UMCSENTx"]       # series with long gaps after 1971:08
# Market-based groups (rates/FX, stock market) are observed in real time; all
# other FRED-MD series are lagged one month in the 'lagged macro' robustness
# check (as in the paper's Online Appendix C.6).
REALTIME_GROUPS = (6, 8)


def build_dataset(data_dir, source="LW", lag_macro=False):
    if source == "LW":
        Y = B.load_liu_wu(os.path.join(data_dir, "liu_wu_monthly_zero_yields_1-120m.csv"))
    elif source == "UK":                                   # new market: UK gilts (Bank of England curve)
        Y = B.load_boe(os.path.join(data_dir, "boe_uk_gilt_monthend_zero_yields.csv"))
    else:
        Y = B.load_gsw(os.path.join(data_dir, "gsw_monthend_zero_yields.csv"))
    fwd, rx, y1 = B.yield_curve_data(Y)
    X, groups, _ = B.load_fred_md(os.path.join(data_dir, "fred_md_2026-11.csv"),
                                  os.path.join(data_dir, "fred_md_appendix.csv"))
    X = X.drop(columns=DROP_MACRO).ffill()                  # 2 tiny gaps (CP3Mx, COMPAPFFx)
    groups = groups.drop(DROP_MACRO)
    if lag_macro:
        slow = [c for c in X.columns if groups[c] not in REALTIME_GROUPS]
        X[slow] = X[slow].shift(1)
    idx = pd.period_range(SAMPLE_START, EXT_END + 12, freq="M")
    d = dict(fwd=fwd.reindex(idx), rx=rx.reindex(idx), macro=X.reindex(idx), groups=groups.values,
             macro_names=list(X.columns), yields=Y)
    return d


LIN = {"PCR (3 PCs)": ("pcr", 3), "PCR (5 PCs)": ("pcr", 5), "OLS (all 10 fwd rates)": ("ols", None),
       "PLS (3)": ("pls", 3), "PLS (5)": ("pls", 5), "Ridge": ("ridge", None), "Lasso": ("lasso", None),
       "Elastic net": ("enet", None)}
LIN_MACRO = {"PCR (8 PCs, macro+fwd)": ("pcr", 8), "PLS (8)": ("pls", 8), "Ridge": ("ridge", None),
             "Lasso": ("lasso", None), "Elastic net": ("enet", None)}
TREES = {"Gradient boosted trees": "gbt", "Random forest": "rf", "Extremely randomised trees": "et"}
NN_YIELDS = {"NN 1 layer (3)": M.NNSpec(main=[3]), "NN 2 layers (3,3)": M.NNSpec(main=[3, 3]),
             "NN 3 layers (3,3,3)": M.NNSpec(main=[3, 3, 3])}
NN_MACRO = {"NN 1 layer (32), fwd direct": M.NNSpec(main=[32], exog="direct"),
            "NN 2 layers (32,16), fwd direct": M.NNSpec(main=[32, 16], exog="direct"),
            "NN 3 layers (32,16,8), fwd direct": M.NNSpec(main=[32, 16, 8], exog="direct"),
            "NN 1 layer (32), fwd net (3,3)": M.NNSpec(main=[32], exog=[3, 3]),
            "NN group ensemble, fwd direct": M.NNSpec(group_layers=[1], exog="direct"),
            "NN group ensemble, fwd net (3,3)": M.NNSpec(group_layers=[1], exog=[3, 3])}
LSTM_YIELDS = {"LSTM (4 cells), last 12 months of fwd rates": 12}
GRID_YIELDS = [(d, l) for d in (0.2, 0.4) for l in (0.5, 1.0)]          # authors' CP grid
GRID_MACRO = [(d, l) for d in (0.3, 0.5) for l in (1.0, 0.1, 0.01)]     # authors' LN grid


def oos_dates(d, start=OOS_START, end=EXT_END):
    return [t for t in d["fwd"].index if start <= t <= end]


def _train_rows(d, t, timing):
    lag = 12 if timing == "corrected" else 1
    return d["fwd"].loc[:t - lag].index


def run_model(name, family, d, timing="corrected", K=40, n_avg=10, seed=0, verbose=False,
              nn_refit=60, tree_refit=12, tree_tune=60):
    dates = oos_dates(d)
    out = np.full((len(dates), len(B.MATS)), np.nan)
    use_macro = family.endswith("macro")
    meta = {"refits": []}
    model, last_fit, last_tune = None, None, None
    t0 = time.time()
    for i, t in enumerate(dates):
        rows = _train_rows(d, t, timing)
        F, R = d["fwd"].loc[rows].values, d["rx"].loc[rows].values
        f_t = d["fwd"].loc[[t]].values
        if use_macro:
            Xm_tr, xm = d["macro"].loc[rows].values, d["macro"].loc[[t]].values
            Xall, xall = np.hstack([Xm_tr, F]), np.hstack([xm, f_t])
        else:
            Xall, xall = F, f_t
        if family.startswith("lin"):
            kind, nc = (LIN_MACRO if use_macro else LIN)[name]
            if use_macro and kind == "pcr":            # Ludvigson–Ng (2009): 8 macro PCs + Cochrane–Piazzesi factor
                sc = M.StandardScaler().fit(Xm_tr); p = M.PCA(nc).fit(sc.transform(Xm_tr))
                cp = M.LinearRegression().fit(F, R.mean(1))
                Z = np.column_stack([p.transform(sc.transform(Xm_tr)), cp.predict(F)])
                z = np.column_stack([p.transform(sc.transform(xm)), cp.predict(f_t)])
                out[i] = M.fit_predict_linear("ols", Z, R, z)
            else:
                out[i] = M.fit_predict_linear(kind, Xall, R, xall, nc)
        elif family.startswith("tree"):
            if model is None or (t - last_tune).n >= tree_tune:
                model = M.TreeModel(TREES[name]); model.tune(Xall, R); last_tune = t; last_fit = None
                meta["refits"].append((str(t), model.hp))
            if last_fit is None or (t - last_fit).n >= tree_refit:
                model.fit(Xall, R); last_fit = t
            out[i] = model.predict(xall)
        elif family.startswith("nn"):
            spec = (NN_MACRO if use_macro else NN_YIELDS)[name]
            grid = GRID_MACRO if use_macro else GRID_YIELDS
            if use_macro:
                A, Ae, a, ae = M.nn_inputs(Xm_tr, F, xm, f_t)
            else:
                A, Ae, a, ae = M.nn_inputs(F, None, f_t, None)
            if model is None or (t - last_fit).n >= nn_refit:
                model = M.NNEnsemble(spec, K=K, n_avg=n_avg, groups=d["groups"], seed=seed)
                model.fit(A, Ae, R, grid); last_fit = t
                meta["refits"].append((str(t), np.bincount(model.config_choice, minlength=len(grid)).tolist()))
                if verbose: print(f"  {name} refit {t} ({time.time()-t0:.0f}s)", flush=True)
            out[i] = model.predict(a, ae)
        elif family == "lstm_yields":
            L = LSTM_YIELDS[name]
            Fall = d["fwd"]
            if model is None or (t - last_fit).n >= nn_refit:
                sc = M.MinMaxScaler((-1, 1)).fit(Fall.loc[:rows[-1]].values)
                pos = {p: k for k, p in enumerate(Fall.index)}
                tr = [r for r in rows if pos[r] >= L - 1]
                Xs = np.stack([sc.transform(Fall.iloc[pos[r] - L + 1: pos[r] + 1].values) for r in tr])
                model = M.LSTMEnsemble(H=4, K=K // 2 if K >= 20 else K, n_avg=min(n_avg, 10), seed=seed)
                model.fit(Xs, d["rx"].loc[tr].values); last_fit = t; model.sc = sc
                meta["refits"].append((str(t), np.bincount(model.config_choice, minlength=2).tolist()))
                if verbose: print(f"  LSTM refit {t} ({time.time()-t0:.0f}s)", flush=True)
            k = Fall.index.get_loc(t)
            xs = np.clip(model.sc.transform(Fall.iloc[k - L + 1: k + 1].values), -1, 1)[None]
            out[i] = model.predict(xs)
    meta["seconds"] = time.time() - t0
    return pd.DataFrame(out, index=pd.PeriodIndex(dates), columns=[f"rx{n}" for n in B.MATS]), meta


def save_forecast(path, fc, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = fc.copy(); out.index = out.index.astype(str); out.index.name = "forecast_date"
    out.to_csv(path, float_format="%.8f")
    with open(path.replace(".csv", ".json"), "w") as f:
        json.dump(meta, f, default=str)


def load_forecast(path):
    fc = pd.read_csv(path, index_col=0)
    fc.index = pd.PeriodIndex(fc.index, freq="M")
    meta = json.load(open(path.replace(".csv", ".json"))) if os.path.exists(path.replace(".csv", ".json")) else {}
    return fc, meta


def cached(path, fn):
    """Forecasts are stored as CSV (+ JSON metadata) so they load with any pandas version."""
    if os.path.exists(path):
        return load_forecast(path)
    fc, meta = fn()
    save_forecast(path, fc, meta)
    return fc, meta
