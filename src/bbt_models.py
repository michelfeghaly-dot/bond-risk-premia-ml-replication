"""
Forecasting models for the BBT (2021) replication.

Linear / tree models use scikit-learn. Neural networks are implemented in
NumPy so that the exact architectures of the authors' Keras code can be
reproduced without a deep-learning framework (the notebook then runs on any
machine / Colab CPU):
  * 'hybrid' nets: macro block -> dense ReLU layers, concatenated with the
    forward rates (either directly or through their own small 'fwd-rate net')
    -> dropout -> linear output layer for the 6 maturities;
  * 'group ensemble' nets: the first macro layer is block-diagonal, one small
    sub-network per FRED-MD economic group;
  * yields-only nets: forward rates -> dense ReLU layers -> output.
Training follows the authors: MinMax(-1,1) inputs, last 15% of the training
window as validation, early stopping (patience 20, max 500 epochs), dropout
and L1+L2 penalties on hidden kernels chosen on the validation set, an
ensemble of random initialisations of which the best by validation loss are
averaged, and re-training every 60 months.
"""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, ElasticNetCV, LassoCV, Ridge
from sklearn.model_selection import PredefinedSplit
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
import warnings
warnings.filterwarnings("ignore")


import inspect
# scikit-learn renamed n_alphas -> alphas=<int> in 1.7; support both so the notebook runs on Colab's version
_NALPHA = {"n_alphas": 50} if "n_alphas" in inspect.signature(LassoCV).parameters else {"alphas": 50}


def val_split(n, frac=0.85):
    ntr = int(round(n * frac))
    return ntr, PredefinedSplit(np.r_[np.full(ntr, -1), np.zeros(n - ntr)])


# ----------------------------------------------------------------------------
# Linear models (re-estimated every month)
# ----------------------------------------------------------------------------
def fit_predict_linear(kind, Xtr, Ytr, xte, ncomp=None):
    sc = StandardScaler().fit(Xtr)
    Xs, xs = sc.transform(Xtr), sc.transform(xte)
    if kind == "ols":
        return LinearRegression().fit(Xs, Ytr).predict(xs)
    if kind == "pcr":
        p = PCA(ncomp).fit(Xs)
        return LinearRegression().fit(p.transform(Xs), Ytr).predict(p.transform(xs))
    if kind == "pls":
        return PLSRegression(ncomp, scale=False).fit(Xs, Ytr).predict(xs)
    ntr, ps = val_split(len(Xs))
    out = np.empty((1, Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if kind == "ridge":                       # validation-chosen penalty
            best, bl = None, np.inf
            for a in np.logspace(-3, 4, 15):
                m = Ridge(a).fit(Xs[:ntr], Ytr[:ntr, j])
                l = np.mean((m.predict(Xs[ntr:]) - Ytr[ntr:, j]) ** 2)
                if l < bl: best, bl = a, l
            out[0, j] = Ridge(best).fit(Xs, Ytr[:, j]).predict(xs)[0]
        elif kind == "lasso":
            out[0, j] = LassoCV(cv=ps, max_iter=5000, **_NALPHA).fit(Xs, Ytr[:, j]).predict(xs)[0]
        elif kind == "enet":                      # authors' grid (NNFuncBib.ElasticNet_Exog_Plain)
            out[0, j] = ElasticNetCV(cv=ps, max_iter=5000, **_NALPHA, l1_ratio=[.1, .3, .5, .7, .9],
                                     random_state=42).fit(Xs, Ytr[:, j]).predict(xs)[0]
    return out


# ----------------------------------------------------------------------------
# Trees (hyper-parameters chosen on the 85/15 split every 60 months)
# ----------------------------------------------------------------------------
TREE_GRIDS = {
    "rf": [dict(max_depth=d, max_features=f, min_samples_leaf=l) for d in (3, 6) for f in (0.33, 1.0) for l in (5, 20)],
    "et": [dict(max_depth=d, max_features=f, min_samples_leaf=l) for d in (3, 6) for f in (0.33, 1.0) for l in (5, 20)],
    "gbt": [dict(max_depth=d, learning_rate=lr, n_estimators=n) for d in (1, 2) for lr in (0.01, 0.05) for n in (100, 300)],
}


def make_tree(kind, hp, seed=0):
    if kind == "rf":  return RandomForestRegressor(300, random_state=seed, n_jobs=2, **hp)
    if kind == "et":  return ExtraTreesRegressor(300, random_state=seed, n_jobs=2, **hp)
    if kind == "gbt": return GradientBoostingRegressor(subsample=0.8, random_state=seed, **hp)


class TreeModel:
    def __init__(self, kind): self.kind, self.hp, self.models = kind, None, None

    def tune(self, X, Y):
        ntr = int(round(len(X) * 0.85)); best, bl = None, np.inf
        for hp in TREE_GRIDS[self.kind]:
            l = np.mean((self._fit(hp, X[:ntr], Y[:ntr]).__call__(X[ntr:]) - Y[ntr:]) ** 2)
            if l < bl: best, bl = hp, l
        self.hp = best

    def _fit(self, hp, X, Y):
        if self.kind == "gbt":
            ms = [make_tree("gbt", hp).fit(X, Y[:, j]) for j in range(Y.shape[1])]
            return lambda x: np.column_stack([m.predict(x) for m in ms])
        m = make_tree(self.kind, hp).fit(X, Y)
        return lambda x: m.predict(x).reshape(len(x), -1)

    def fit(self, X, Y): self.models = self._fit(self.hp, X, Y)

    def predict(self, x): return self.models(x)


# ----------------------------------------------------------------------------
# Neural networks in NumPy (batched over the ensemble of initialisations)
# ----------------------------------------------------------------------------
class NNSpec:
    """main: list of hidden sizes for the main block (macro, or fwd rates in
    yields-only nets); group_layers: per-group node counts, e.g. [1] or [2, 1]
    (replaces main); exog: None (no fwd rates branch), 'direct' or list of
    hidden sizes for the fwd-rate net."""
    def __init__(self, main=None, group_layers=None, exog=None):
        self.main, self.group_layers, self.exog = main, group_layers, exog


def _he(rng, K, i, o, bias=False):
    fan = o if bias else i                       # Keras he_normal: 1-D bias uses its own length
    return rng.normal(0, np.sqrt(2.0 / fan), (K, i, o))


class NNEnsemble:
    def __init__(self, spec: NNSpec, K=100, n_avg=10, lr=1e-3, batch=32, max_epochs=500,
                 patience=20, groups=None, seed=0, monitor="mse"):
        self.spec, self.K, self.n_avg, self.lr = spec, K, n_avg, lr
        self.monitor = monitor
        self.batch, self.max_epochs, self.patience = batch, max_epochs, patience
        self.groups, self.seed = groups, seed

    # --- architecture -------------------------------------------------------
    def _build(self, d_main, d_exog, n_out, rng):
        K, P, masks = self.K, [], []
        sizes = [d_main]
        if self.spec.group_layers is not None:
            g = self.groups; G = np.unique(g)
            prev_assign = g                                    # group of each input
            for nodes in self.spec.group_layers:
                assign = np.repeat(G, nodes)
                M = (prev_assign[:, None] == assign[None, :]).astype(float)
                P.append([_he(rng, K, M.shape[0], M.shape[1]) * M, _he(rng, K, 1, M.shape[1], True)])
                masks.append(M); prev_assign = assign
            h_main = len(prev_assign)
        else:
            for h in self.spec.main:
                P.append([_he(rng, K, sizes[-1], h), _he(rng, K, 1, h, True)]); masks.append(None); sizes.append(h)
            h_main = sizes[-1]
        n_main = len(P)
        h_ex = 0
        if self.spec.exog == "direct":
            h_ex = d_exog
        elif isinstance(self.spec.exog, list):
            s = d_exog
            for h in self.spec.exog:
                P.append([_he(rng, K, s, h), _he(rng, K, 1, h, True)]); masks.append(None); s = h
            h_ex = s
        P.append([_he(rng, K, h_main + h_ex, n_out) * 0.1, np.zeros((K, 1, n_out))])
        masks.append(None)
        return P, masks, n_main

    def _forward(self, P, Xm, Xe, drop, rng, train):
        acts, cache = Xm, []
        n_main = self.n_main
        def dense(a, Wb, M, penal_layer):
            if train and drop > 0:
                if a.ndim == 2:
                    a = np.broadcast_to(a, (self.K,) + a.shape)
                m = (rng.random(a.shape) > drop) / (1 - drop); a = a * m
            else:
                m = None
            z = a @ Wb[0] + Wb[1]
            h = np.maximum(z, 0)
            cache.append((a, z, m))
            return h
        h = Xm
        for l in range(n_main):
            h = dense(h, P[l], self.masks[l], True)
        if self.spec.exog == "direct":
            h = np.concatenate([h, np.broadcast_to(Xe, (self.K,) + Xe.shape[-2:])], -1)
        elif isinstance(self.spec.exog, list):
            he = Xe
            for l in range(n_main, len(P) - 1):
                he = dense(he, P[l], None, True)
            h = np.concatenate([h, he], -1)
        if train and drop > 0:
            m = (rng.random(h.shape) > drop) / (1 - drop); h2 = h * m
        else:
            m = None; h2 = h
        out = h2 @ P[-1][0] + P[-1][1]
        cache.append((h2, None, m))
        return out, cache

    def _backward(self, P, cache, dout, l1l2):
        G = [None] * len(P)
        a_last, _, m_last = cache[-1]
        G[-1] = [np.swapaxes(a_last, -1, -2) @ dout, dout.sum(-2, keepdims=True)]
        dh = dout @ np.swapaxes(P[-1][0], -1, -2)
        if m_last is not None: dh = dh * m_last
        n_main = self.n_main
        h_main = P[n_main - 1][0].shape[-1]
        d_main, d_ex = dh[..., :h_main], dh[..., h_main:]

        def back(idx_layers, d):
            for l in reversed(idx_layers):
                a, z, m = cache[l]
                dz = d * (z > 0)
                gW = np.swapaxes(a, -1, -2) @ dz if a.ndim == 3 else np.einsum("bi,kbo->kio", a, dz)
                gW = gW + l1l2 * (np.sign(P[l][0]) + 2 * P[l][0])
                if self.masks[l] is not None: gW = gW * self.masks[l]
                G[l] = [gW, dz.sum(-2, keepdims=True)]
                if l > idx_layers[0]:
                    d = dz @ np.swapaxes(P[l][0], -1, -2)
                    if cache[l][2] is not None: d = d * cache[l][2]
        back(list(range(n_main)), d_main)
        if isinstance(self.spec.exog, list):
            back(list(range(n_main, len(P) - 1)), d_ex)
        return G

    def _train_config(self, Xm, Xe, Y, drop, l1l2, rng):
        n = len(Y); ntr = int(round(n * 0.85))
        P, self.masks, self.n_main = self._build(Xm.shape[1], 0 if Xe is None else Xe.shape[1], Y.shape[1], rng)
        mom = [[np.zeros_like(w) for w in L] for L in P]; vel = [[np.zeros_like(w) for w in L] for L in P]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        best = np.full(self.K, np.inf); bestP = [[w.copy() for w in L] for L in P]; wait = np.zeros(self.K, int)
        active = np.ones(self.K, bool)
        Xv_m, Yv = Xm[ntr:], Y[ntr:]; Xv_e = None if Xe is None else Xe[ntr:]
        for ep in range(self.max_epochs):
            perm = rng.permutation(ntr)
            for s in range(0, ntr, self.batch):
                idx = perm[s:s + self.batch]
                out, cache = self._forward(P, Xm[idx], None if Xe is None else Xe[idx], drop, rng, True)
                dout = 2 * (out - Y[idx]) / (len(idx) * Y.shape[1])
                G = self._backward(P, cache, dout, l1l2)
                step += 1
                for L, gL, mL, vL in zip(P, G, mom, vel):
                    for q in range(2):
                        g = gL[q] * active[:, None, None]
                        mL[q] = b1 * mL[q] + (1 - b1) * g; vL[q] = b2 * vL[q] + (1 - b2) * g * g
                        L[q] -= active[:, None, None] * self.lr * (mL[q] / (1 - b1 ** step)) / (np.sqrt(vL[q] / (1 - b2 ** step)) + eps)
            pv, _ = self._forward(P, Xv_m, Xv_e, 0.0, rng, False)
            vl = np.mean((pv - Yv) ** 2, axis=(-1, -2))
            if self.monitor == "mse+penalty":           # Keras' val_loss includes kernel penalties
                for l in range(len(P) - 1):
                    vl = vl + l1l2 * (np.abs(P[l][0]).sum((-1, -2)) + (P[l][0] ** 2).sum((-1, -2)))
            imp = vl < best - 1e-6
            for L, BL in zip(P, bestP):
                for q in range(2):
                    BL[q][imp] = L[q][imp]
            best[imp] = vl[imp]; wait[imp] = 0; wait[~imp] += 1
            active = wait < self.patience
            if not active.any():
                break
        self.epochs_run = ep + 1
        return bestP, best

    def fit(self, Xm, Xe, Y, grid):
        """Grid search per ensemble member on validation loss (as the authors'
        NNGridSearchWrapper), then keep each member's best configuration."""
        rng = np.random.default_rng(self.seed)
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0)
        Ys = (Y - self.y_mu) / self.y_sd
        cand = []
        for drop, l1l2 in grid:
            r = np.random.default_rng(self.seed)              # same inits across configs
            P, vl = self._train_config(Xm, Xe, Ys, drop, l1l2, r)
            cand.append((P, vl))
        V = np.stack([c[1] for c in cand])                      # (configs, K)
        pick = V.argmin(0)
        self.P = [[np.stack([cand[pick[k]][0][l][q][k] for k in range(self.K)]) for q in range(2)]
                  for l in range(len(cand[0][0]))]
        self.val_loss = V[pick, np.arange(self.K)]
        self.top = np.argsort(self.val_loss)[: self.n_avg]
        self.config_choice = pick

    def predict(self, xm, xe):
        out, _ = self._forward(self.P, xm, xe, 0.0, None, False)
        out = out[:, 0, :] * self.y_sd + self.y_mu               # (K, n_out)
        return out[self.top].mean(0)


def nn_inputs(Xm_tr, Xe_tr, xm, xe):
    """MinMax(-1, 1) scaling fitted on the training window; test inputs are
    clipped to the training range (matters only for extreme months, e.g. 2020)."""
    s1 = MinMaxScaler((-1, 1)).fit(Xm_tr)
    A, a = s1.transform(Xm_tr), np.clip(s1.transform(xm), -1, 1)
    if Xe_tr is None:
        return A, None, a, None
    s2 = MinMaxScaler((-1, 1)).fit(Xe_tr)
    return A, s2.transform(Xe_tr), a, np.clip(s2.transform(xe), -1, 1)


# ----------------------------------------------------------------------------
# LSTM (extension, Lecture 7): reads the last L months of forward rates as a sequence
# ----------------------------------------------------------------------------
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMEnsemble:
    """One-layer LSTM with H cells and a linear output layer, written in NumPy and
    batched over K random initialisations (same training protocol as NNEnsemble:
    85/15 chronological validation, early stopping, best n_avg members averaged)."""
    def __init__(self, H=4, K=40, n_avg=10, lr=3e-3, batch=32, max_epochs=300, patience=20, seed=0):
        self.H, self.K, self.n_avg, self.lr = H, K, n_avg, lr
        self.batch, self.max_epochs, self.patience, self.seed = batch, max_epochs, patience, seed

    def _init(self, D, O, rng):
        K, H = self.K, self.H
        s = 1.0 / np.sqrt(H)
        P = {"W": rng.uniform(-s, s, (K, D, 4 * H)), "U": rng.uniform(-s, s, (K, H, 4 * H)),
             "b": np.zeros((K, 1, 4 * H)), "V": rng.uniform(-s, s, (K, H, O)), "c": np.zeros((K, 1, O))}
        P["b"][..., H:2 * H] = 1.0                          # forget-gate bias = 1 (standard)
        return P

    def _forward(self, P, X):
        K, H = self.K, self.H
        B, T, _ = X.shape
        h = np.zeros((K, B, H)); c = np.zeros((K, B, H)); cache = []
        for t in range(T):
            z = X[:, t, :] @ P["W"] + h @ P["U"] + P["b"]
            i, f, o, g = _sig(z[..., :H]), _sig(z[..., H:2 * H]), _sig(z[..., 2 * H:3 * H]), np.tanh(z[..., 3 * H:])
            c_new = f * c + i * g; tc = np.tanh(c_new); h_new = o * tc
            cache.append((h, c, i, f, o, g, tc)); h, c = h_new, c_new
        return h @ P["V"] + P["c"], h, cache

    def _backward(self, P, X, h_last, cache, dy, l2):
        H = self.H
        G = {k: np.zeros_like(v) for k, v in P.items()}
        G["V"] = np.swapaxes(h_last, -1, -2) @ dy + 2 * l2 * P["V"]; G["c"] = dy.sum(-2, keepdims=True)
        dh = dy @ np.swapaxes(P["V"], -1, -2); dc = np.zeros_like(dh)
        for t in reversed(range(X.shape[1])):
            h_prev, c_prev, i, f, o, g, tc = cache[t]
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            di, df, dg = dc * g, dc * c_prev, dc * i
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g ** 2)], -1)
            G["W"] += np.einsum("bd,kbz->kdz", X[:, t, :], dz)
            G["U"] += np.swapaxes(h_prev, -1, -2) @ dz
            G["b"] += dz.sum(-2, keepdims=True)
            dh = dz @ np.swapaxes(P["U"], -1, -2); dc = dc * f
        G["W"] += 2 * l2 * P["W"]; G["U"] += 2 * l2 * P["U"]
        return G

    def _train(self, X, Y, l2, rng):
        n = len(Y); ntr = int(round(n * 0.85))
        P = self._init(X.shape[2], Y.shape[1], rng)
        m = {k: np.zeros_like(v) for k, v in P.items()}; v = {k: np.zeros_like(v) for k, v in P.items()}
        best = np.full(self.K, np.inf); bestP = {k: w.copy() for k, w in P.items()}
        wait = np.zeros(self.K, int); active = np.ones(self.K, bool); step = 0
        for ep in range(self.max_epochs):
            perm = rng.permutation(ntr)
            for s in range(0, ntr, self.batch):
                idx = perm[s:s + self.batch]
                out, hl, cache = self._forward(P, X[idx])
                dy = 2 * (out - Y[idx]) / (len(idx) * Y.shape[1])
                G = self._backward(P, X[idx], hl, cache, dy, l2); step += 1
                for k in P:
                    g = G[k] * active[:, None, None]
                    m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
                    P[k] -= active[:, None, None] * self.lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
            pv, _, _ = self._forward(P, X[ntr:])
            vl = np.mean((pv - Y[ntr:]) ** 2, axis=(-1, -2))
            imp = vl < best - 1e-6
            for k in P:
                bestP[k][imp] = P[k][imp]
            best[imp] = vl[imp]; wait[imp] = 0; wait[~imp] += 1
            active = wait < self.patience
            if not active.any():
                break
        return bestP, best

    def fit(self, X, Y, grid=(1e-3, 1e-2)):
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0)
        Ys = (Y - self.y_mu) / self.y_sd
        cand = [self._train(X, Ys, l2, np.random.default_rng(self.seed)) for l2 in grid]
        V = np.stack([c[1] for c in cand]); pick = V.argmin(0)
        self.P = {k: np.stack([cand[pick[j]][0][k][j] for j in range(self.K)]) for k in cand[0][0]}
        self.val_loss = V[pick, np.arange(self.K)]; self.top = np.argsort(self.val_loss)[: self.n_avg]
        self.config_choice = pick

    def predict(self, x):
        out, _, _ = self._forward(self.P, x)
        return (out[:, 0, :] * self.y_sd + self.y_mu)[self.top].mean(0)
