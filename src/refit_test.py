"""Robustness of the look-ahead result: re-train yields-only networks every 12 months
(instead of 60) under both timings. Usage: python src/refit_test.py "NN 1 layer (3)" nn_yields 12"""
import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bbt_run as R, bbt_core as B
d=R.build_dataset(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
name=sys.argv[1]; fam=sys.argv[2]; refit=int(sys.argv[3])
out={}
for timing in ["corrected","original"]:
    fc,_=R.run_model(name,fam,d,timing,K=100,n_avg=10,nn_refit=refit)
    idx=fc.index[fc.index<=R.REPL_END]; y=d["rx"].loc[idx].values; f=fc.loc[idx].values; bm=B.historical_mean_benchmark(d["rx"],idx)
    out[timing]=100*B.r2_oos(y.mean(1),f.mean(1),bm.mean(1))
    R.save_forecast(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "forecasts", f"refit{refit}__{fam}__{name.replace(' ','_').replace('(','').replace(')','').replace(',','_')}__{timing}.csv"), fc, {"nn_refit":refit})
print(name, "refit", refit, {k:round(v,1) for k,v in out.items()}, "inflation", round(out["original"]-out["corrected"],1), flush=True)
