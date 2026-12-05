"""
Interpretability (Lecture 7: 'regularisation and interpretability are critical in finance').
Group permutation importance of the hybrid network 'NN 1 layer (32), fwd direct'.
For the networks trained in January 2014 and January 2019 (the same seeds and data as in the
forecasting run), we shuffle one FRED-MD group (or the forward rates) across the months the
network was used and measure the increase in mean squared error of the equal-weight portfolio
forecast. Output: out/forecasts/group_importance.csv (copied to out/tables/T9 by analysis.py) and out/figures/F6_group_importance.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bbt_core as B, bbt_run as R, bbt_models as M
from run_all import DATA, ROOT

d = R.build_dataset(DATA)
spec, grid = R.NN_MACRO["NN 1 layer (32), fwd direct"], R.GRID_MACRO
groups = pd.Series(d["groups"], index=d["macro_names"])
windows = {"Model trained Jan-2014, used 2014–2017": ("2014-01", "2017-12"),
           "Model trained Jan-2019, used 2019–2023": ("2019-01", "2023-12")}
rng = np.random.default_rng(0)
rows = []
for lab, (a, b) in windows.items():
    t0 = pd.Period(a, "M")
    tr = R._train_rows(d, t0, "corrected")
    Xm, F, Y = d["macro"].loc[tr].values, d["fwd"].loc[tr].values, d["rx"].loc[tr].values
    A, Ae, _, _ = M.nn_inputs(Xm, F, Xm[:1], F[:1])
    net = M.NNEnsemble(spec, K=100, n_avg=10, groups=d["groups"], seed=0); net.fit(A, Ae, Y, grid)
    dates = pd.period_range(a, b, freq="M")
    xm_raw, xf_raw = d["macro"].loc[dates].values, d["fwd"].loc[dates].values
    y = d["rx"].loc[dates].values.mean(1)

    def mse(xm, xf):
        preds = []
        for i, t in enumerate(dates):              # scalers re-fitted monthly, as in the forecasting run
            rws = R._train_rows(d, t, "corrected")
            _, _, a1, e1 = M.nn_inputs(d["macro"].loc[rws].values, d["fwd"].loc[rws].values, xm[i:i + 1], xf[i:i + 1])
            preds.append(net.predict(a1, e1).mean())
        return np.mean((y - np.array(preds)) ** 2)
    base = mse(xm_raw, xf_raw)
    blocks = {B.GROUP_NAMES[g]: np.where(groups.values == g)[0] for g in sorted(groups.unique())}
    for name, cols in list(blocks.items()) + [("Forward rates (yield curve)", None)]:
        inc = []
        for r in range(10):
            p = rng.permutation(len(dates))
            xm, xf = xm_raw.copy(), xf_raw.copy()
            if cols is None: xf = xf[p]
            else: xm[:, cols] = xm[p][:, cols]
            inc.append(100 * (mse(xm, xf) / base - 1))
        rows.append({"Window": lab, "Input block": name, "MSE increase when shuffled (%)": np.mean(inc),
                     "Std across shuffles": np.std(inc)})
        print(lab, name, round(np.mean(inc), 1), flush=True)
T = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "out", "forecasts"), exist_ok=True)
T.to_csv(os.path.join(ROOT, "out", "forecasts", "group_importance.csv"), index=False)

order = T[T.Window == list(windows)[1]].sort_values("MSE increase when shuffled (%)")["Input block"].tolist()
os.makedirs(os.path.join(ROOT, "out", "figures"), exist_ok=True)
fig, ax = plt.subplots(figsize=(7.2, 3.4))
y0 = np.arange(len(order)); h = 0.38
for k, (lab, col) in enumerate(zip(windows, ["#257de0", "#f47230"])):
    v = T[T.Window == lab].set_index("Input block").loc[order, "MSE increase when shuffled (%)"]
    ax.barh(y0 + (k - 0.5) * h, v.values, h, color=col, label=lab)
ax.set_yticks(y0); ax.set_yticklabels(order, fontsize=8); ax.axvline(0, color="#888", lw=0.8)
ax.set_xlabel("Increase in forecast MSE when the block is shuffled (%)")
ax.set_title("What the hybrid network relies on: permutation importance by input block")
ax.legend(fontsize=7.5, loc="lower right")
fig.savefig(os.path.join(ROOT, "out", "figures", "F6_group_importance.png"), bbox_inches="tight", dpi=150)
print(T.round(2).to_string())
