# Bond Risk Premia with Machine Learning: leakage-corrected replication and post-publication test

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/michelfeghaly-dot/bond-risk-premia-ml-replication/blob/main/bond_risk_premia_ml_replication.ipynb)

Capstone project (Type B: replication + new context), AI for Finance, MiF AG-2, IE University.

This project replicates **Bianchi, Büchner & Tamoni (2021), "Bond Risk Premiums with Machine Learning", *Review of
Financial Studies* 34(2)** with the timing fix of its **corrigendum** (same issue, pp. 1090–1103). It then tests the
models on a period the authors never saw: forecasts made 2018–2024, with returns realised 2019–2025. Finally it turns
the forecasts into an investable bond-timing strategy with transaction costs.

## Run it

**Google Colab (no installation):** click the *Open in Colab* badge above ([direct link](https://colab.research.google.com/github/michelfeghaly-dot/bond-risk-premia-ml-replication/blob/main/bond_risk_premia_ml_replication.ipynb)) and choose
*Runtime → Run all*. The first cell clones this repository.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook bond_risk_premia_ml_replication.ipynb     # or:
python src/analysis.py                                     # rebuild all tables and figures (~2 min)
python src/run_all.py lin trees nn orig robust uk           # re-estimate every model from scratch (~3 h, 2 CPU cores)
```

The notebook has three run modes:

| `RUN_MODE` | What it does | Time |
|---|---|---|
| `cached` (default) | Rebuilds every table and figure from the forecasts in `out/forecasts/` | ~2 min |
| `smoke` | Re-estimates two models from scratch and checks them against the cached forecasts | ~5 min |
| `full` | Re-estimates all 60+ forecast series | ~2–3 h |

## Contents

| Path | What it is |
|---|---|
| `bond_risk_premia_ml_replication.ipynb` | Main notebook: data, leakage checks, models, every table and figure |
| `src/bbt_core.py` | Data construction (forward rates, excess returns, cohort returns), evaluation tests, CER, strategy |
| `src/bbt_models.py` | Linear, tree and neural-network models. NNs are in NumPy, gradients checked numerically |
| `src/bbt_run.py` | Recursive expanding-window forecasting with *corrected* (t−12) or *original* (t−1) timing |
| `src/run_all.py` | Runs every experiment and caches forecasts as CSV |
| `src/analysis.py` | Produces `out/tables/*` and `out/figures/*` |
| `src/refit_test.py` | Look-ahead test with networks re-trained every 12 months |
| `src/importance.py` | Group permutation importance of the hybrid network (Table T9, Figure F6) |
| `data/` | Public input data (below) and the published R² values used for the fidelity comparison |
| `out/forecasts.zip` | Cached out-of-sample forecasts (CSV) and run metadata (JSON); unpacked automatically |

## Headline results

| | Result |
|---|---|
| Replication, 1989–2017 | Rank correlation 0.81 between our and the corrigendum's out-of-sample R² across 30 models; key macro network 20.9% vs 18.2% published |
| Look-ahead bias | The original (t−1) timing adds 13–31 pp of R² to models re-estimated monthly or yearly |
| Post-publication, forecasts 2018–2024 | Macro neural-network combination R² 20.7% (Clark–West p = 0.05); linear models negative |
| Strategy, 1990–2025 | Sharpe 0.55 vs 0.35 for the historical-mean benchmark; max drawdown −10.5% vs −24.3%; break-even cost > 700 bp |
| New market: UK gilts | US macro + UK yields network combination R² 10.0% (1989–2017, p = 0.01) and 48.5% (2018–2024); UK curve alone ≈ 0 |
| Extension (Lecture 7) | An LSTM reading 12 months of curves underperforms the simple networks; the 2019 macro network relied on the housing and labour-market blocks |

## Data (all public)

| File | Source |
|---|---|
| `liu_wu_monthly_zero_yields_1-120m.csv` | Liu & Wu (2021, JFE), "Reconstructing the yield curve", monthly zero yields (authors' website) |
| `fred_md_2026-11.csv`, `fred_md_appendix.csv` | FRED-MD, Federal Reserve Bank of St. Louis (McCracken & Ng, 2016), Nov-2026 vintage and group appendix |
| `boe_uk_gilt_monthend_zero_yields.csv` | Bank of England, nominal government liability (gilt) spot curve, month-end, 1–10y (two missing months in 1972 interpolated) |
| `gsw_monthend_zero_yields.csv` | Gürkaynak, Sack & Wright (2007), Federal Reserve `feds200628.csv`, month-end, 1–10y |
| `published_r2oos.csv` | R² values transcribed from BBT (2021) Tables 1–2 and corrigendum Tables R1–R2 |

## Leakage controls

* **Corrected timing:** a model used at month *t* is trained only on 12-month returns realised by *t* (*s ≤ t−12*).
  The *original* timing (*s ≤ t−1*) is run for comparison.
* Scalers, PCA and hyper-parameters are fitted on each training window only. Validation is the last 15% of that window, in time order.
* The mean-variance covariance matrix uses only forecast errors already realised.
* The notebook asserts these properties before running anything.

## Acknowledgement of generative AI

Claude (Anthropic) assisted with code drafting, debugging and editing. All modelling choices, results and
interpretations were checked by the author.
