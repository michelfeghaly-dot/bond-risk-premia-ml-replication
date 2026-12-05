"""
Turns cached forecasts into every table and figure of the manuscript.
Usage: python src/analysis.py      -> out/tables/*.csv|md, out/figures/*.png
"""
import os, sys, pickle, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bbt_core as B
import bbt_run as R
from run_all import key, DATA, ROOT

TAB, FIG = os.path.join(ROOT, "out", "tables"), os.path.join(ROOT, "out", "figures")
_zip = os.path.join(ROOT, "out", "forecasts.zip")             # cached forecasts ship as one zip in the repository
if os.path.exists(_zip) and not os.path.isdir(os.path.join(ROOT, "out", "forecasts")):
    import zipfile; zipfile.ZipFile(_zip).extractall(os.path.join(ROOT, "out"))
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
PERIODS = {"1989–2017 (replication)": (R.OOS_START, R.REPL_END),
           "2018–2024 (post-publication)": (R.REPL_END + 1, R.EXT_END)}
COLS = ["rx2", "rx3", "rx4", "rx5", "rx7", "rx10", "EW"]
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "grey": "#8a8a8a", "ink": "#222222"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 150})

D = R.build_dataset(DATA)
RX = D["rx"]


def load(family, name, timing="corrected", variant="LW"):
    p = key(family, name, timing, variant)
    if not os.path.exists(p):
        return None
    return R.load_forecast(p)[0]


def add_ew(fc):
    fc = fc.copy(); fc["EW"] = fc[COLS[:-1]].mean(1); return fc


RXE = add_ew(RX.set_axis(COLS[:-1], axis=1))
DATES_ALL = pd.PeriodIndex(R.oos_dates(D))
BENCH = add_ew(pd.DataFrame(B.historical_mean_benchmark(RX, DATES_ALL), index=DATES_ALL, columns=COLS[:-1]))


def scores(fc, period):
    a, b = PERIODS[period]
    idx = fc.index[(fc.index >= a) & (fc.index <= b)]
    y, f, m = RXE.loc[idx], fc.loc[idx], BENCH.loc[idx]
    r2 = {c: 100 * B.r2_oos(y[c].values, f[c].values, m[c].values) for c in COLS}
    p = {c: B.clark_west_p(y[c].values, f[c].values, m[c].values) for c in COLS}
    return r2, p


# ---------------------------------------------------------------------------
# registry of all models and forecasts
# ---------------------------------------------------------------------------
REG = []
for n in R.LIN: REG.append(("Yields only", "lin_yields", n))
for n in R.TREES: REG.append(("Yields only", "tree_yields", n))
for n in R.NN_YIELDS: REG.append(("Yields only", "nn_yields", n))
for n in R.LSTM_YIELDS: REG.append(("Yields only", "lstm_yields", n))
for n in R.LIN_MACRO: REG.append(("Macro + yields", "lin_macro", n))
for n in R.TREES: REG.append(("Macro + yields", "tree_macro", n))
for n in R.NN_MACRO: REG.append(("Macro + yields", "nn_macro", n))

FC = {}
for s, fam, n in REG:
    f = load(fam, n)
    if f is not None:
        FC[(s, n)] = add_ew(f)
for s, fam in [("Yields only", "nn_yields"), ("Macro + yields", "nn_macro")]:
    nets = [FC[(s, n)] for (ss, ff, n) in REG if ss == s and ff == fam and (s, n) in FC]
    if nets:
        FC[(s, "NN equal-weight combination")] = sum(nets) / len(nets)
print("forecast sets available:", len(FC))

PUB = pd.read_csv(os.path.join(DATA, "published_r2oos.csv"))
PUB["set"] = PUB["set"].map({"yields": "Yields only", "macro": "Macro + yields"})


def fmt(x, d=1):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def to_md(df, path, floatfmt=1):
    df2 = df.copy()
    for c in df2.columns:
        if pd.api.types.is_float_dtype(df2[c]):
            df2[c] = df2[c].map(lambda v: fmt(v, floatfmt))
    df2 = df2.astype(str)
    lines = ["| " + " | ".join(df2.columns) + " |", "|" + "|".join(["---"] * len(df2.columns)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in df2.values]
    open(path, "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# T2/T3: fidelity vs the corrigendum (1989–2017), all models
# ---------------------------------------------------------------------------
rows = []
for (s, n), f in FC.items():
    r2, p = scores(f, "1989–2017 (replication)")
    pub = PUB[(PUB.set == s) & (PUB.model == n) & (PUB.version == "corrected")]
    row = {"Predictors": s, "Model": n}
    for c in COLS: row[f"R2 {c}"] = r2[c]
    row["CW p (EW)"] = p["EW"]
    for c in ["rx2", "rx10", "EW"]:
        row[f"Published {c}"] = pub[c].iloc[0] if len(pub) else np.nan
    rows.append(row)
T_FID = pd.DataFrame(rows)
T_FID.to_csv(os.path.join(TAB, "T2_replication_r2oos_1989_2017.csv"), index=False)
fid = T_FID[["Predictors", "Model", "R2 rx2", "R2 rx5", "R2 rx10", "R2 EW", "CW p (EW)", "Published rx2", "Published rx10", "Published EW"]]
to_md(fid.rename(columns=lambda c: c.replace("R2 ", "Ours ")), os.path.join(TAB, "T2_replication_r2oos_1989_2017.md"))
ok = T_FID.dropna(subset=["Published EW"])
if len(ok) > 3:
    rho = ok[["R2 EW", "Published EW"]].rank().corr().iloc[0, 1]
    summary = {"n_models_compared": int(len(ok)), "spearman_rank_corr_EW": float(rho),
               "median_abs_gap_EW_pp": float((ok["R2 EW"] - ok["Published EW"]).abs().median()),
               "sign_agreement_EW": float(np.mean(np.sign(ok["R2 EW"]) == np.sign(ok["Published EW"])))}
    json.dump(summary, open(os.path.join(TAB, "T2_fidelity_summary.json"), "w"), indent=1)
    print("fidelity:", summary)

# ---------------------------------------------------------------------------
# T4: look-ahead (original) vs corrected timing
# ---------------------------------------------------------------------------
rows = []
for s, fam, n in REG:
    fo = load(fam, n, "original")
    if fo is None or (s, n) not in FC:
        continue
    ro, _ = scores(add_ew(fo), "1989–2017 (replication)")
    rc, _ = scores(FC[(s, n)], "1989–2017 (replication)")
    po = PUB[(PUB.set == s) & (PUB.model == n) & (PUB.version == "original")]
    pc = PUB[(PUB.set == s) & (PUB.model == n) & (PUB.version == "corrected")]
    rows.append({"Predictors": s, "Model": n, "Ours: look-ahead": ro["EW"], "Ours: corrected": rc["EW"],
                 "Ours: inflation (pp)": ro["EW"] - rc["EW"],
                 "Paper: published": po["EW"].iloc[0] if len(po) else np.nan,
                 "Paper: corrigendum": pc["EW"].iloc[0] if len(pc) else np.nan,
                 "Paper: inflation (pp)": (po["EW"].iloc[0] - pc["EW"].iloc[0]) if len(po) and len(pc) else np.nan})
T_LA = pd.DataFrame(rows)
T_LA.to_csv(os.path.join(TAB, "T4_lookahead_effect.csv"), index=False)
to_md(T_LA, os.path.join(TAB, "T4_lookahead_effect.md"))

# ---------------------------------------------------------------------------
# T5: post-publication test 2018–2024 (forecast dates; returns realised 2019–2025)
# ---------------------------------------------------------------------------
rows = []
for (s, n), f in FC.items():
    r2, p = scores(f, "2018–2024 (post-publication)")
    r2r, _ = scores(f, "1989–2017 (replication)")
    rows.append({"Predictors": s, "Model": n, "R2 2y": r2["rx2"], "R2 5y": r2["rx5"], "R2 10y": r2["rx10"],
                 "R2 EW": r2["EW"], "CW p (EW)": p["EW"], "R2 EW 1989–2017": r2r["EW"]})
T_EXT = pd.DataFrame(rows)
T_EXT.to_csv(os.path.join(TAB, "T5_post_publication_2018_2024.csv"), index=False)
to_md(T_EXT, os.path.join(TAB, "T5_post_publication_2018_2024.md"))

# ---------------------------------------------------------------------------
# Economic value: CER (paper / corrigendum Table R3) and investable strategy
# ---------------------------------------------------------------------------
FULL = RX.index[(RX.index >= R.SAMPLE_START) & (RX.index <= R.EXT_END)]
EH_FULL = pd.DataFrame(B.historical_mean_benchmark(RX, FULL), index=FULL, columns=COLS[:-1])
Rc_all = B.cohort_monthly_excess_returns(D["yields"])
Rc = pd.DataFrame(index=D["yields"].index).index
RC = {t: Rc_all[i] for i, t in enumerate(D["yields"].index)}


def full_forecast(fc):
    """Model forecasts on OOS dates; EH forecasts before (only used to seed the
    covariance of forecast errors so that allocations can start in 1989)."""
    f = EH_FULL.copy()
    f.loc[fc.index, COLS[:-1]] = fc[COLS[:-1]].values
    return f


def allocation(fc, cols):
    """cols index the six maturities (0..5) or 6 = equal-weight bond portfolio."""
    f = full_forecast(fc); f["EW"] = f[COLS[:-1]].mean(1)
    y = RXE.loc[FULL]
    W, U, _ = B.mv_allocation(f[COLS].values, y[COLS].values, FULL, cols, gamma=5.0)
    W = pd.DataFrame(W, index=FULL); U = pd.Series(U, index=FULL)
    return W.loc[DATES_ALL], U.loc[DATES_ALL]


def ew_to_maturities(W):
    """A weight on the equal-weight portfolio = that weight / 6 in each maturity."""
    return pd.DataFrame(np.repeat(W.values / 6.0, 6, axis=1), index=W.index, columns=range(6))


ALLOC_SETS = {"2-year bond": [0], "10-year bond": [5], "Equal-weight bond portfolio": [6], "All six maturities": list(range(6))}
ECON_MODELS = [("Yields only", "PCR (3 PCs)"), ("Yields only", "NN equal-weight combination"),
               ("Macro + yields", "Elastic net"), ("Macro + yields", "Extremely randomised trees"),
               ("Macro + yields", "NN 1 layer (32), fwd direct"), ("Macro + yields", "NN group ensemble, fwd net (3,3)"),
               ("Macro + yields", "NN equal-weight combination")]
ECON_MODELS = [m for m in ECON_MODELS if m in FC]
EH_ALLOC = {k: allocation(BENCH, v) for k, v in ALLOC_SETS.items()}
rows = []
for m in ECON_MODELS:
    for per, (a, b) in PERIODS.items():
        row = {"Predictors": m[0], "Model": m[1], "Period": per}
        for k, cols in ALLOC_SETS.items():
            W, U = allocation(FC[m], cols)
            sel = (U.index >= a) & (U.index <= b)
            cer, p = B.cer_gain(U[sel].values, EH_ALLOC[k][1][sel].values)
            row[f"CER {k} (%)"] = cer; row[f"p {k}"] = p
        rows.append(row)
T_CER = pd.DataFrame(rows)
T_CER.to_csv(os.path.join(TAB, "T6_cer_gains.csv"), index=False)
to_md(T_CER, os.path.join(TAB, "T6_cer_gains.md"), 2)


def strategy(W, cost_bp=0.0):
    """Monthly P&L of the 12-cohort implementation of weights W (DataFrame on OOS dates)."""
    dates = W.index
    Warr = W.values
    Rarr = np.stack([RC[t] for t in dates])
    rets, turn = B.cohort_strategy(Warr, Rarr, 0, len(dates) - 1, cost_bp)
    months = dates[12:] + 1                     # month in which the return is earned
    s = pd.Series(rets, index=months); tv = pd.Series(turn, index=months)
    ok = s.index <= pd.Period("2025-12", "M")
    return s[ok], tv[ok]


def nw_ols(y, X, lags=6):
    X = np.column_stack([np.ones(len(y)), X]); beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta; n = len(y); XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1); G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return beta, beta / np.sqrt(np.diag(V))


P_ = lambda x: pd.Period(x, "M")      # periods are defined by the month in which returns are earned
STRAT_PERIODS = {"Full 1990–2025": (P_("1990-01"), P_("2025-12")), "1990–2018": (P_("1990-01"), P_("2018-12")),
                 "2019–2025": (P_("2019-01"), P_("2025-12"))}
passive_W = pd.DataFrame(1.0 / 6, index=DATES_ALL, columns=range(6))     # buy-and-hold equal-weight ladder
S_EH, TV_EH = strategy(ew_to_maturities(EH_ALLOC["Equal-weight bond portfolio"][0]))
S_PAS, _ = strategy(passive_W)
rows, SERIES = [], {"Historical-mean benchmark (EH)": S_EH, "Passive equal-weight ladder": S_PAS}
for m in ECON_MODELS:
    W, _ = allocation(FC[m], ALLOC_SETS["Equal-weight bond portfolio"])
    W = ew_to_maturities(W)
    s0, tv = strategy(W)
    SERIES[f"{m[1]} [{m[0]}]"] = s0
    for per, (a, b) in STRAT_PERIODS.items():
        sel = (s0.index >= a) & (s0.index <= b)
        x, xe, xp = s0[sel], S_EH[sel], S_PAS[sel]
        st = B.perf_stats(x.values)
        beta, tt = nw_ols(x.values, np.column_stack([xe.values, xp.values]))
        dmu = x.mean() - xe.mean(); dtv = tv[sel].mean() - TV_EH[sel].mean()
        be = 1e4 * dmu / dtv if (dtv > 0 and dmu > 0) else np.nan     # undefined when there is no gain
        net5 = B.perf_stats(strategy(W, 5.0)[0][sel].values)["Sharpe"]
        sd, pboot = B.stationary_bootstrap_sharpe_diff(x.values, xe.values, n_boot=1000)
        rows.append({"Predictors": m[0], "Model": m[1], "Period": per, **st,
                     "Sharpe EH": B.perf_stats(xe.values)["Sharpe"], "Sharpe passive": B.perf_stats(xp.values)["Sharpe"],
                     "Boot. p (Sharpe > EH)": pboot,
                     "Alpha vs EH+passive (% p.a.)": 1200 * beta[0], "Alpha t (NW)": tt[0],
                     "Avg monthly turnover (x NAV)": tv[sel].mean(), "Break-even cost (bp)": be,
                     "Sharpe net 5bp": net5})
T_STR = pd.DataFrame(rows)
T_STR.to_csv(os.path.join(TAB, "T7_strategy_performance.csv"), index=False)
to_md(T_STR, os.path.join(TAB, "T7_strategy_performance.md"), 2)
bench_rows = []
for nm, s in [("Historical-mean benchmark (EH)", S_EH), ("Passive equal-weight ladder", S_PAS)]:
    for per, (a, b) in STRAT_PERIODS.items():
        sel = (s.index >= a) & (s.index <= b)
        bench_rows.append({"Strategy": nm, "Period": per, **B.perf_stats(s[sel].values)})
pd.DataFrame(bench_rows).to_csv(os.path.join(TAB, "T7b_benchmark_strategies.csv"), index=False)
to_md(pd.DataFrame(bench_rows), os.path.join(TAB, "T7b_benchmark_strategies.md"), 2)

# ---------------------------------------------------------------------------
# T8 robustness
# ---------------------------------------------------------------------------
rows = []
for s, fam, n in REG:
    base = FC.get((s, n))
    if base is None:
        continue
    for var, lab in [("GSW", "GSW yields instead of Liu–Wu"), ("LWlagmacro", "Macro data lagged 1 month"),
                     ("LWseed1", "Different random seed")]:
        f = load(fam, n, "corrected", var)
        if f is None:
            continue
        if var == "GSW":                          # evaluate on GSW returns
            dg = R.build_dataset(DATA, source="GSW"); rxg = add_ew(dg["rx"].set_axis(COLS[:-1], axis=1))
            bg = add_ew(pd.DataFrame(B.historical_mean_benchmark(dg["rx"], DATES_ALL), index=DATES_ALL, columns=COLS[:-1]))
            ff = add_ew(f)
            out = {}
            for per, (a, b) in PERIODS.items():
                idx = ff.index[(ff.index >= a) & (ff.index <= b)]
                out[per] = 100 * B.r2_oos(rxg.loc[idx, "EW"].values, ff.loc[idx, "EW"].values, bg.loc[idx, "EW"].values)
        else:
            out = {per: scores(add_ew(f), per)[0]["EW"] for per in PERIODS}
        rows.append({"Predictors": s, "Model": n, "Variation": lab,
                     "Baseline EW R2 1989–2017": scores(base, "1989–2017 (replication)")[0]["EW"],
                     "Variation EW R2 1989–2017": out["1989–2017 (replication)"],
                     "Baseline EW R2 2018–2024": scores(base, "2018–2024 (post-publication)")[0]["EW"],
                     "Variation EW R2 2018–2024": out["2018–2024 (post-publication)"]})
T_ROB = pd.DataFrame(rows)
T_ROB.to_csv(os.path.join(TAB, "T8_robustness.csv"), index=False)
to_md(T_ROB, os.path.join(TAB, "T8_robustness.md"))

# ---------------------------------------------------------------------------
# FIGURES
# ---------------------------------------------------------------------------
# F1: forecasting design
fig, ax = plt.subplots(figsize=(7.2, 2.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 3.2); ax.axis("off")
def bar(x0, x1, y, col, txt, tc="white"):
    ax.add_patch(plt.Rectangle((x0, y), x1 - x0, 0.6, color=col, lw=0))
    ax.text((x0 + x1) / 2, y + 0.3, txt, ha="center", va="center", color=tc, fontsize=8)
bar(2, 44, 2.2, C["blue"], "Training (first 85%)"); bar(44, 56, 2.2, C["aqua"], "Validation (15%)")
bar(56, 71, 2.2, "#d9d9d9", "12-month gap", C["ink"]); bar(72, 75, 2.2, C["orange"], "")
ax.text(76, 2.5, "forecast at t\n(return realised t+12)", va="center", fontsize=8, color=C["ink"])
ax.text(2, 1.75, "Corrected timing: train only on returns already realised at t (s ≤ t−12)", fontsize=8, color=C["ink"])
bar(2, 57, 0.6, C["blue"], "Training (first 85%)"); bar(57, 71, 0.6, C["aqua"], "Validation (15%)"); bar(72, 75, 0.6, C["orange"], "")
ax.text(76, 0.9, "forecast at t", va="center", fontsize=8, color=C["ink"])
ax.text(2, 0.15, "Original (look-ahead) timing: train on s ≤ t−1, i.e. returns realised up to t+11", fontsize=8, color=C["ink"])
fig.savefig(os.path.join(FIG, "F1_design.png"), bbox_inches="tight"); plt.close(fig)

# F2: cumulative out-of-sample gain (Goyal-Welch style), EW portfolio
fig, ax = plt.subplots(figsize=(7.2, 3.2))
plot_models = [(("Macro + yields", "NN 1 layer (32), fwd direct"), C["blue"], "-", "NN 1 layer (32), fwd direct (macro + yields)"),
               (("Macro + yields", "NN equal-weight combination"), C["orange"], "--", "NN combination (macro + yields)"),
               (("Yields only", "NN equal-weight combination"), C["aqua"], "-.", "NN combination (yields only)"),
               (("Macro + yields", "Elastic net"), C["yellow"], ":", "Elastic net (macro + yields)")]
for m, col, ls, lab in plot_models:
    if m not in FC: continue
    f = FC[m]; idx = f.index
    gain = ((RXE.loc[idx, "EW"] - BENCH.loc[idx, "EW"]) ** 2 - (RXE.loc[idx, "EW"] - f["EW"]) ** 2).cumsum()
    ax.plot(idx.to_timestamp(), 1e4 * gain.values, color=col, ls=ls, lw=1.8, label=lab)
ax.axhline(0, color="#888888", lw=0.8)
ax.axvline(pd.Timestamp("2018-01-01"), color=C["ink"], lw=0.8, ls="--")
ax.text(pd.Timestamp("2018-04-01"), ax.get_ylim()[1], "post-publication →", fontsize=8, va="top")
ax.set_ylabel("Cumulative squared-error gain\nvs historical mean (×10⁴)")
ax.set_title("Out-of-sample gain over the historical mean, equal-weight bond portfolio")
ax.legend(loc="lower left", fontsize=7.5)
fig.savefig(os.path.join(FIG, "F2_cumulative_oos_gain.png"), bbox_inches="tight"); plt.close(fig)

# F3: look-ahead inflation
if len(T_LA):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    short = {"PCR (3 PCs)": "PCR 3", "Elastic net": "Elastic net", "Extremely randomised trees": "Extra trees",
             "Random forest": "Random forest", "NN 1 layer (3)": "NN (3)", "NN 2 layers (3,3)": "NN (3,3)",
             "NN 1 layer (32), fwd direct": "NN (32)", "NN group ensemble, fwd net (3,3)": "NN group ens."}
    short.update({"NN group ensemble, fwd net (3,3)": "NN group", "NN 1 layer (32), fwd direct": "NN (32)",
                  "Extremely randomised trees": "Extra trees", "Random forest": "Rand. forest", "Elastic net": "Elastic net"})
    lab = [f"{short.get(m, m)}\n({'Y' if s == 'Yields only' else 'M+Y'})" for s, m in zip(T_LA.Predictors, T_LA.Model)]
    x = np.arange(len(T_LA)); w = 0.38
    ax.bar(x - w / 2, T_LA["Ours: inflation (pp)"], w, color=C["blue"], label="Our replication")
    ax.bar(x + w / 2, T_LA["Paper: inflation (pp)"], w, color=C["orange"], label="Paper (published − corrigendum)")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7)
    ax.set_ylabel("R²oos added by look-ahead\n(percentage points, EW)"); ax.axhline(0, color="#888", lw=0.8)
    ax.set_title("How much the 11-month look-ahead inflates out-of-sample R² (1989–2017)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "F3_lookahead_inflation.png"), bbox_inches="tight"); plt.close(fig)

# F4: strategy wealth and drawdowns
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
plot_s = [("NN 1 layer (32), fwd direct [Macro + yields]", C["blue"], "-", "NN 1 layer (32), fwd direct (macro + yields)"),
          ("NN equal-weight combination [Macro + yields]", C["orange"], "--", "NN combination (macro + yields)"),
          ("Historical-mean benchmark (EH)", C["grey"], "-", "Historical-mean benchmark"),
          ("Passive equal-weight ladder", C["aqua"], ":", "Passive equal-weight ladder (w = 1)")]
for k, col, ls, lab in plot_s:
    if k not in SERIES: continue
    s = SERIES[k]; wealth = np.exp(s.cumsum()); dd = wealth / wealth.cummax() - 1
    axs[0].plot(s.index.to_timestamp(), wealth.values, color=col, ls=ls, lw=1.6, label=lab)
    axs[1].plot(s.index.to_timestamp(), 100 * dd.values, color=col, ls=ls, lw=1.2)
axs[0].set_ylabel("Growth of $1\n(excess of 1-year rate)")
axs[0].set_title("Timing the equal-weight Treasury ladder (12 staggered 1-year cohorts, γ = 5)")
axs[0].legend(fontsize=7.5, loc="upper left"); axs[1].set_ylabel("Drawdown (%)")
for a in axs: a.axvline(pd.Timestamp("2019-01-01"), color=C["ink"], lw=0.8, ls="--")
fig.savefig(os.path.join(FIG, "F4_strategy.png"), bbox_inches="tight"); plt.close(fig)

# F5: 10-year forecasts vs realised
fig, ax = plt.subplots(figsize=(7.2, 3.0))
idx = DATES_ALL
ax.plot(idx.to_timestamp(), 100 * RXE.loc[idx, "rx10"].values, color="#bbbbbb", lw=1.0, label="Realised 12-month excess return")
ax.plot(idx.to_timestamp(), 100 * BENCH.loc[idx, "rx10"].values, color=C["grey"], lw=1.4, label="Historical mean")
for m, col, ls, lab in plot_models[:2]:
    if m in FC:
        ax.plot(idx.to_timestamp(), 100 * FC[m].loc[idx, "rx10"].values, color=col, ls=ls, lw=1.4, label=lab)
ax.axhline(0, color="#888", lw=0.8); ax.set_ylabel("% (10-year bond)")
ax.set_title("10-year bond: forecasts vs realised excess returns (forecast date on x-axis)")
ax.legend(fontsize=7.5, ncol=2, loc="lower left")
fig.savefig(os.path.join(FIG, "F5_forecasts_10y.png"), bbox_inches="tight"); plt.close(fig)
# F6: permutation importance (computed by src/importance.py)
p9 = os.path.join(ROOT, "out", "forecasts", "group_importance.csv")
if os.path.exists(p9):
    T9 = pd.read_csv(p9); T9.to_csv(os.path.join(TAB, "T9_group_importance.csv"), index=False)
    wins = list(dict.fromkeys(T9.Window))
    order = T9[T9.Window == wins[-1]].sort_values("MSE increase when shuffled (%)")["Input block"].tolist()
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); y0 = np.arange(len(order)); h = 0.38
    for k, (lab, col) in enumerate(zip(wins, [C["blue"], C["orange"]])):
        v = T9[T9.Window == lab].set_index("Input block").loc[order]
        ax.barh(y0 + (k - 0.5) * h, v["MSE increase when shuffled (%)"].values, h, color=col, label=lab,
                xerr=v["Std across shuffles"].values, error_kw={"elinewidth": 0.6, "ecolor": "#777"})
    ax.set_yticks(y0); ax.set_yticklabels(order, fontsize=8); ax.axvline(0, color="#888", lw=0.8)
    ax.set_xlabel("Increase in forecast MSE when the block is shuffled (%)")
    ax.set_title("What the hybrid network relies on (permutation importance by input block)")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(FIG, "F6_group_importance.png"), bbox_inches="tight"); plt.close(fig)
print("tables:", sorted(os.listdir(TAB))); print("figures:", sorted(os.listdir(FIG)))

# ---------------------------------------------------------------------------
# T4b: look-ahead with networks re-trained every 12 months (src/refit_test.py)
# ---------------------------------------------------------------------------
rows = []
for n in R.NN_YIELDS:
    tag = n.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_")
    pc = os.path.join(ROOT, "out", "forecasts", f"refit12__nn_yields__{tag}__corrected.csv")
    po = os.path.join(ROOT, "out", "forecasts", f"refit12__nn_yields__{tag}__original.csv")
    if os.path.exists(pc) and os.path.exists(po):
        rc = scores(add_ew(R.load_forecast(pc)[0]), "1989–2017 (replication)")[0]["EW"]
        ro = scores(add_ew(R.load_forecast(po)[0]), "1989–2017 (replication)")[0]["EW"]
        base = T_LA[(T_LA.Model == n)]
        rows.append({"Model": n, "Re-training": "every 12 months", "Look-ahead R2 EW": ro, "Corrected R2 EW": rc,
                     "Inflation (pp)": ro - rc,
                     "Inflation with 60-month re-training (pp)": base["Ours: inflation (pp)"].iloc[0] if len(base) else np.nan})
if rows:
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "T4b_lookahead_by_retraining_frequency.csv"), index=False)
    print(pd.DataFrame(rows).round(1).to_string())

# ---------------------------------------------------------------------------
# T10: new market, UK gilts (Bank of England curve), US FRED-MD macro
# ---------------------------------------------------------------------------
UKD = R.build_dataset(DATA, source="UK")
RXU = add_ew(UKD["rx"].set_axis(COLS[:-1], axis=1))
BU = add_ew(pd.DataFrame(B.historical_mean_benchmark(UKD["rx"], DATES_ALL), index=DATES_ALL, columns=COLS[:-1]))
UK_FC = {}
for s, fam, n in REG:
    f = load(fam, n, "corrected", "UK")
    if f is not None:
        UK_FC[(s, n)] = add_ew(f)
for s, fam in [("Yields only", "nn_yields"), ("Macro + yields", "nn_macro")]:
    nets = [UK_FC[(s, n)] for (ss, ff, n) in REG if ss == s and ff == fam and (s, n) in UK_FC]
    if len(nets) > 1:
        UK_FC[(s, "NN equal-weight combination")] = sum(nets) / len(nets)
UK_FULL_EH = pd.DataFrame(B.historical_mean_benchmark(UKD["rx"], FULL), index=FULL, columns=COLS[:-1])
rows = []
for (s, n), f in UK_FC.items():
    row = {"Predictors": s if s == "Yields only" else "US macro + UK yields", "Model": n}
    for per, (a, b) in PERIODS.items():
        idx = f.index[(f.index >= a) & (f.index <= b)]
        row[f"R2 EW {per[:9]}"] = 100 * B.r2_oos(RXU.loc[idx, "EW"].values, f.loc[idx, "EW"].values, BU.loc[idx, "EW"].values)
        row[f"CW p {per[:9]}"] = B.clark_west_p(RXU.loc[idx, "EW"].values, f.loc[idx, "EW"].values, BU.loc[idx, "EW"].values)
    # CER of timing the equal-weight gilt ladder (mean-variance, gamma 5), full OOS period
    ff = UK_FULL_EH.copy(); ff.loc[f.index, COLS[:-1]] = f[COLS[:-1]].values; ff["EW"] = ff[COLS[:-1]].mean(1)
    yy = RXU.loc[FULL]
    _, U, _ = B.mv_allocation(ff[COLS].values, yy[COLS].values, FULL, [6], gamma=5.0)
    fe = UK_FULL_EH.copy(); fe["EW"] = fe.mean(1)
    _, Ue, _ = B.mv_allocation(fe[COLS].values, yy[COLS].values, FULL, [6], gamma=5.0)
    U = pd.Series(U, index=FULL).loc[DATES_ALL]; Ue = pd.Series(Ue, index=FULL).loc[DATES_ALL]
    row["CER gain EW ladder 1989–2024 (%)"], row["CER p"] = B.cer_gain(U.values, Ue.values)
    rows.append(row)
if rows:
    T10 = pd.DataFrame(rows); T10.to_csv(os.path.join(TAB, "T10_uk_gilts.csv"), index=False)
    to_md(T10, os.path.join(TAB, "T10_uk_gilts.md"), 2); print(T10.round(2).to_string())
