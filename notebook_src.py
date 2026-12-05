# %% [markdown]
# # Bond Risk Premia with Machine Learning: replication, look-ahead correction, and a post-publication test
# **Capstone (Type B), AI for Finance, MiF AG-2, IE University**
#
# Replicates Bianchi, Büchner & Tamoni (2021, *Review of Financial Studies* 34(2), 1046–1089) together with its
# corrigendum (RFS 34(2), 1090–1103). Then applies the method to a new context: data published after the paper
# (forecasts made 2018–2024, returns realised 2019–2025), turned into an investable bond-timing strategy with
# transaction costs.
#
# **How to run.** `Runtime → Run all`. The notebook uses only public data shipped in `data/` and standard
# packages (numpy, pandas, scipy, scikit-learn, matplotlib), all preinstalled on Colab.
# * `RUN_MODE = "cached"` (default, ~2 min): rebuilds every table and figure from the forecasts saved in `out/forecasts/`.
# * `RUN_MODE = "smoke"` (~5 min): re-estimates one linear model and one neural network from scratch with small
#   ensembles, and checks that they reproduce the cached forecasts closely (a reproducibility test).
# * `RUN_MODE = "full"` (~2–3 h on a 2-core CPU): re-estimates every model from scratch.

# %%
import os, sys, subprocess
RUN_MODE = "cached"          # "cached" | "smoke" | "full"
REPO = "https://github.com/<your-github-username>/bond-risk-premia-ml-replication.git"
if not os.path.exists("src/bbt_core.py"):                 # running on Colab: fetch the repository
    if not os.path.exists("bond-risk-premia-ml-replication"):
        subprocess.run(["git", "clone", "-q", REPO], check=True)
    os.chdir("bond-risk-premia-ml-replication")
sys.path.insert(0, "src")
import zipfile
if os.path.exists("out/forecasts.zip") and not os.path.isdir("out/forecasts"):
    zipfile.ZipFile("out/forecasts.zip").extractall("out")    # cached out-of-sample forecasts
import numpy as np, pandas as pd
import bbt_core as B, bbt_run as R, bbt_models as M
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 2)
print("working directory:", os.getcwd())

# %% [markdown]
# ## 1. Data
# * **Yields.** Liu & Wu (2021) monthly zero-coupon curve, 1–120 months (the dataset the corrigendum uses).
#   Annual forward rates $f^{(n)}_t = p^{(n-1)}_t - p^{(n)}_t$ for $n=1..10$ are the yield predictors.
# * **Targets.** 12-month log excess returns $rx^{(n)}_{t+12} = p^{(n-1)}_{t+12} - p^{(n)}_t - y^{(1)}_t$ for
#   $n \in \{2,3,4,5,7,10\}$, indexed at the forecast date $t$.
# * **Macro.** FRED-MD (Nov-2026 vintage), 126 series with the McCracken–Ng stationarity transforms. Three series
#   with long gaps after 1971 are dropped, leaving 123. Each series is mapped to the 8 economic groups used for group ensembling.
# * **Robustness data.** Gürkaynak–Sack–Wright (Fed) month-end zero yields.
# * **New market.** Bank of England month-end nominal gilt spot curve, 1–10 years (UK gilts).

# %%
d = R.build_dataset("data")
print("sample:", d["fwd"].index.min(), "to", d["fwd"].index.max())
print("macro series:", d["macro"].shape[1], "| groups:", pd.Series(d["groups"]).map(B.GROUP_NAMES).value_counts().to_dict())
display(d["rx"].loc["1971-08":"2024-12"].describe().T.mul(100).round(2).rename_axis("12m excess return, %"))

# %% [markdown]
# ### Leakage checks
# 1. Every return used for training at date $t$ must be realised by $t$: corrected timing trains on $s \le t-12$.
# 2. Scalers and PCA are fitted on the training window only (inside each model call).
# 3. The cohort decomposition used by the trading strategy must add up exactly to the 12-month returns.

# %%
t = pd.Period("2000-06", "M")
rows = R._train_rows(d, t, "corrected")
assert rows.max() == t - 12, "corrected timing must stop at t-12"
assert R._train_rows(d, t, "original").max() == t - 1
Rc = B.cohort_monthly_excess_returns(d["yields"])
assert np.nanmax(np.abs(Rc.sum(1) - B.yield_curve_data(d["yields"])[1].values)) < 1e-12
print("last training row at", t, "->", rows.max(), "| cohort returns add up to rx: OK")

# %% [markdown]
# ## 2. Models (as in the authors' code, re-implemented in numpy/scikit-learn)
# * **Linear:** PCR (3/5 PCs), OLS on all 10 forward rates, PLS, ridge, lasso, elastic net. Penalties are chosen on the
#   last 15% of each training window, with the authors' elastic-net grid. Re-estimated every month.
# * **Trees:** gradient boosting, random forest, extremely randomised trees. Hyper-parameters are chosen on the 85/15
#   split every 5 years and the trees are refitted every 12 months.
# * **Neural networks:** yields-only nets (3), (3,3), (3,3,3); an **LSTM** reading the last 12 months of forward rates (extension, Lecture 7); and hybrid macro nets:
#   * macro → dense ReLU layers, concatenated with forward rates (direct, or through a 3-3 "fwd-rate net");
#   * group ensembles: one node per FRED-MD group.
#
#   Training settings: MinMax(−1,1) inputs, dropout, L1+L2 penalties on the authors' grids, early stopping
#   (patience 20), 100 random initialisations of which the 10 with the lowest validation loss are averaged,
#   re-training every 60 months.
#
# The networks are written in numpy (`src/bbt_models.py`, gradients verified numerically) so the notebook needs no GPU or deep-learning framework.

# %%
if RUN_MODE == "smoke":
    import time
    from run_all import key
    for fam, name in [("lin_yields", "PCR (3 PCs)"), ("nn_yields", "NN 2 layers (3,3)")]:
        t0 = time.time()
        fc, _ = R.run_model(name, fam, d, "corrected", K=100, n_avg=10)
        ref = R.load_forecast(key(fam, name, "corrected", "LW"))[0]
        corr = np.corrcoef(fc.values.ravel(), ref.values.ravel())[0, 1]
        print(f"{name}: re-estimated in {time.time()-t0:.0f}s; correlation with cached forecasts = {corr:.3f}")
elif RUN_MODE == "full":
    subprocess.run([sys.executable, "src/run_all.py", "lin", "trees", "nn", "orig", "robust", "uk"], check=True)
    subprocess.run([sys.executable, "src/importance.py"], check=True)
    for n in ["NN 1 layer (3)", "NN 2 layers (3,3)", "NN 3 layers (3,3,3)"]:
        subprocess.run([sys.executable, "src/refit_test.py", n, "nn_yields", "12"], check=True)

# %%
subprocess.run([sys.executable, "src/analysis.py"], check=True)
T = lambda f: pd.read_csv(f"out/tables/{f}")
from IPython.display import Image, display

# %% [markdown]
# ## 3. Forecasting design (corrected vs look-ahead timing)

# %%
display(Image("out/figures/F1_design.png"))

# %% [markdown]
# ## 4. Replication: out-of-sample $R^2$ vs the historical mean, 1989–2017
# The benchmark is the paper's expectations-hypothesis forecast (expanding mean of realised returns).
# CW p is the one-sided Clark–West test with Newey–West(12) errors. "Published" columns are the corrigendum's numbers.

# %%
display(T("T2_replication_r2oos_1989_2017.csv").round(2))
print(open("out/tables/T2_fidelity_summary.json").read())

# %% [markdown]
# ## 5. The look-ahead bug: how much did it inflate the published results?

# %%
display(T("T4_lookahead_effect.csv").round(2)); display(Image("out/figures/F3_lookahead_inflation.png"))

# %% [markdown]
# **Why doesn't the leak inflate the networks?** They are re-trained only every 60 months, so leaked targets enter
# at just 8 dates. With yearly re-training (`src/refit_test.py`) the look-ahead inflates them as well:

# %%
display(T("T4b_lookahead_by_retraining_frequency.csv").round(2))

# %% [markdown]
# ## 6. New context: does it work after publication? (forecasts 2018–2024, returns realised 2019–2025)

# %%
display(T("T5_post_publication_2018_2024.csv").round(2)); display(Image("out/figures/F2_cumulative_oos_gain.png"))
display(Image("out/figures/F5_forecasts_10y.png"))

# %% [markdown]
# ## 6b. New market: UK gilts (Bank of England curve) with US macro data (FRED-MD)

# %%
display(T("T10_uk_gilts.csv").round(2))

# %% [markdown]
# ## 7. Economic value
# **7a. Certainty-equivalent gains** for a mean-variance investor (γ = 5, weights capped to [−1, 2]), as in the paper.
# The covariance is estimated only from forecast errors already realised.

# %%
display(T("T6_cer_gains.csv").round(3))

# %% [markdown]
# **7b. Investable strategy.** Each month 1/12 of capital opens a 1-year position with the model's weights, so
# monthly returns do not overlap. Reported: Sharpe ratio, maximum drawdown, turnover, break-even transaction cost,
# alpha vs the benchmark strategies (Newey–West t), and a stationary-bootstrap test of the Sharpe-ratio difference.

# %%
display(T("T7_strategy_performance.csv").round(3)); display(T("T7b_benchmark_strategies.csv").round(3))
display(Image("out/figures/F4_strategy.png"))

# %% [markdown]
# ## 8. Interpretability: which economic blocks does the hybrid network use?
# Group permutation importance (Lecture 7: interpretability is critical in finance). We shuffle one FRED-MD group,
# or the forward rates, across the months a trained network was used, and record how much the forecast error rises.

# %%
display(T("T9_group_importance.csv").round(2)); display(Image("out/figures/F6_group_importance.png"))

# %% [markdown]
# ## 9. Robustness: other yield data (GSW), publication-lagged macro data, another random seed

# %%
display(T("T8_robustness.csv").round(2))
