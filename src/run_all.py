"""
Run every forecasting experiment and cache the forecasts in out/forecasts/.
Usage: python src/run_all.py [group ...]   (groups: lin, trees, nn, orig, robust)
Re-running only recomputes what is not cached.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import bbt_run as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, FC = os.path.join(ROOT, "data"), os.path.join(ROOT, "out", "forecasts")
K = int(os.environ.get("BBT_K", 100))          # ensemble size (authors: 100); top-10 averaged
FAST = os.environ.get("BBT_FAST", "0") == "1"  # smoke-test mode for graders: tiny ensembles


def key(family, name, timing, variant):
    s = f"{family}__{name}__{timing}__{variant}"
    return os.path.join(FC, "".join(c if c.isalnum() or c in "_-" else "_" for c in s) + ".csv")


def job(d, family, name, timing="corrected", variant="LW", **kw):
    path = key(family, name, timing, variant)
    t0 = time.time()
    res = R.cached(path, lambda: R.run_model(name, family, d, timing, K=(6 if FAST else K),
                                             n_avg=(3 if FAST else 10), **kw))
    print(f"[{time.strftime('%H:%M:%S')}] {family:10s} {timing:9s} {variant:10s} {name:38s} {time.time()-t0:6.0f}s", flush=True)
    return res


def main(groups):
    d = R.build_dataset(DATA)
    if "lin" in groups:
        for n in R.LIN: job(d, "lin_yields", n)
        for n in R.LIN_MACRO: job(d, "lin_macro", n)
    if "trees" in groups:
        for n in R.TREES: job(d, "tree_yields", n)
        for n in R.TREES: job(d, "tree_macro", n)
    macro_nn = list(R.NN_MACRO)
    if "nn" in groups or "nn_y" in groups:
        for n in R.NN_YIELDS: job(d, "nn_yields", n)
    if "nn" in groups or "nn_m1" in groups:
        for n in macro_nn[:3]: job(d, "nn_macro", n)
    if "nn" in groups or "nn_m2" in groups:
        for n in macro_nn[3:]: job(d, "nn_macro", n)
    if "lstm" in groups or "nn" in groups:
        for n in R.LSTM_YIELDS: job(d, "lstm_yields", n)
    if "orig" in groups:                       # look-ahead timing of the published paper
        for fam, n in [("lin_yields", "PCR (3 PCs)"), ("lin_yields", "Elastic net"), ("lin_macro", "Elastic net"),
                       ("tree_yields", "Extremely randomised trees"), ("tree_macro", "Extremely randomised trees"),
                       ("tree_macro", "Random forest"),
                       ("nn_yields", "NN 1 layer (3)"), ("nn_yields", "NN 2 layers (3,3)"), ("nn_yields", "NN 3 layers (3,3,3)"),
                       ("nn_macro", "NN 1 layer (32), fwd direct"), ("nn_macro", "NN group ensemble, fwd net (3,3)")]:
            job(d, fam, n, timing="original")
    if "uk" in groups or "uk1" in groups or "uk2" in groups:  # new market: UK gilts, US macro (FRED-MD)
        du = R.build_dataset(DATA, source="UK")
        part1 = [("lin_yields", "PCR (3 PCs)"), ("lin_yields", "Elastic net"), ("nn_yields", "NN 1 layer (3)"),
                 ("nn_yields", "NN 2 layers (3,3)"), ("nn_yields", "NN 3 layers (3,3,3)"),
                 ("nn_macro", "NN 1 layer (32), fwd direct")]
        part2 = [("lin_macro", "Ridge"), ("nn_macro", "NN 1 layer (32), fwd net (3,3)"),
                 ("nn_macro", "NN 2 layers (32,16), fwd direct")]
        for fam, n in (part1 if "uk2" not in groups else []) + (part2 if "uk1" not in groups else []):
            job(du, fam, n, variant="UK")
    if "robust" in groups:
        dg = R.build_dataset(DATA, source="GSW")
        for fam, n in [("lin_yields", "PCR (3 PCs)"), ("lin_yields", "Elastic net"),
                       ("nn_yields", "NN 2 layers (3,3)"), ("nn_macro", "NN 1 layer (32), fwd direct")]:
            job(dg, fam, n, variant="GSW")
        dl = R.build_dataset(DATA, lag_macro=True)
        for fam, n in [("nn_macro", "NN 1 layer (32), fwd direct"), ("nn_macro", "NN group ensemble, fwd net (3,3)")]:
            job(dl, fam, n, variant="LWlagmacro")
        for fam, n in [("nn_yields", "NN 2 layers (3,3)"), ("nn_macro", "NN 1 layer (32), fwd direct")]:
            job(d, fam, n, variant="LWseed1", seed=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["lin", "trees", "nn", "orig", "robust", "uk"])
