#!/usr/bin/env python3
"""SCANIA Component X — v2 experiments (publication pipeline).

Protocol (pre-declared):
  * Models are trained on the TRAIN split only (vehicle-level, no look-ahead features).
  * The labelled VALIDATION split is the only data used for calibration, decision tuning,
    conformal calibration and model/policy selection. Validation numbers are honest
    out-of-fold (5-fold cross-fitting); test numbers use calibrators fitted on all of validation.
  * TEST is never used for any choice. The selected configuration is the one with the lowest
    cross-fitted validation cost.

Run:  caffeinate -i python3 scania_v2.py --seeds 5            (full run)
      python3 scania_v2.py --quick 0.15 --seeds 1 --gru-epochs 1 --out results_v2_smoke
"""
import os, sys, time, json, argparse, warnings, traceback, subprocess
if "--gru-only" in sys.argv:
    import torch  # load torch's OpenMP first; LightGBM is never imported in this process
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="2024-34-2/2024-34-2/data")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="results_v2")
ap.add_argument("--quick", type=float, default=1.0)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--gru-seeds", type=int, default=5)
ap.add_argument("--gru-epochs", type=int, default=20)
ap.add_argument("--k-cuts", type=int, default=4)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--n-boot", type=int, default=5000)
ap.add_argument("--models", default="all")
ap.add_argument("--scale-norm", default="none", choices=["none", "split"])
ap.add_argument("--gru-only", action="store_true")
args = ap.parse_args()

OUT = args.out
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
os.makedirs(os.path.join(OUT, "probs"), exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "log_gru.txt" if args.gru_only else "log.txt"), "a")


def log(msg):
    line = "[%7.1fs] %s" % (time.time() - T0, msg)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


log("==== start %s | args %s" % (time.ctime(), json.dumps(vars(args))))

from scipy.optimize import minimize
from scipy.stats import kendalltau, wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, log_loss

COST = np.array([[0, 7, 8, 9, 10],
                 [200, 0, 7, 8, 9],
                 [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7],
                 [500, 400, 300, 200, 0]], dtype=float)
CLASSES = np.arange(5)
UPPER = np.array([6, 12, 24, 48], float)   # interval j: (UPPER[j-1], UPPER[j]] remaining time; j=0 -> class 4
LOWER = np.array([0, 6, 12, 24], float)
SOTA = {"Kim & Kim 2026": 36314, "Dimidov et al. 2025 (CatBoost)": 36724}


def per_truck_cost(y, yhat):
    return COST[np.asarray(y, int), np.asarray(yhat, int)]


def boot_ci(v, n=None, seed=0):
    n = n or args.n_boot
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(v), size=(n, len(v)))
    b = v[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def metrics(y, yhat, P=None, prefix=""):
    y = np.asarray(y, int); yhat = np.asarray(yhat, int)
    c = per_truck_cost(y, yhat)
    d = {prefix + "cost": float(c.sum()),
         prefix + "bal_acc": float(balanced_accuracy_score(y, yhat)),
         prefix + "fail_recall": float(np.mean(yhat[y > 0] > 0)),
         prefix + "far": float(np.mean(yhat[y == 0] > 0))}
    for k in CLASSES:
        d[prefix + "rec_c%d" % k] = float(np.mean(yhat[y == k] == k)) if (y == k).any() else np.nan
    if P is not None:
        d[prefix + "auc48"] = float(roc_auc_score((y > 0).astype(int), 1 - P[:, 0]))
        d[prefix + "nll"] = float(log_loss(y, np.clip(P, 1e-9, 1), labels=CLASSES))
    return d


# ------------------------------------------------------------------ data
def find(name):
    for root, _, files in os.walk(args.data):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


def load_readouts(split):
    cache = os.path.join(args.cache, "cache_%s_readouts.pkl" % split)
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    path = find("%s_operational_readouts.csv" % split)
    head = pd.read_csv(path, nrows=5)
    dt = {c: "float32" for c in head.columns if c not in ("vehicle_id", "time_step")}
    dt.update(vehicle_id="int64", time_step="float32")
    df = pd.read_csv(path, dtype=dt)
    os.makedirs(args.cache, exist_ok=True)
    df.to_pickle(cache)
    return df


def load_specs(split):
    s = pd.read_csv(find("%s_specifications.csv" % split))
    for c in s.columns:
        if c.startswith("Spec_"):
            s[c] = s[c].astype(str).str.replace("Cat", "", regex=False).astype(int)
    return s


log("loading data")
RO = {s: load_readouts(s) for s in ["train", "validation", "test"]}
SPECS = {s: load_specs(s) for s in ["train", "validation", "test"]}
TTE = pd.read_csv(find("train_tte.csv"))
LAB = {s: pd.read_csv(find("%s_labels.csv" % s)) for s in ["validation", "test"]}
FEAT = [c for c in RO["train"].columns if c not in ("vehicle_id", "time_step")]
var_of = lambda c: c.split("_")[0]
VARS = []
for c in FEAT:
    if var_of(c) not in VARS:
        VARS.append(var_of(c))
HIST_VARS = [v for v in VARS if sum(var_of(c) == v for c in FEAT) > 1]
COUNTERS = [c for c in FEAT if var_of(c) not in HIST_VARS]
SPEC_COLS = [c for c in SPECS["train"].columns if c.startswith("Spec_")]
assert not (set(TTE.vehicle_id) & set(LAB["validation"].vehicle_id)), "train/val vehicle overlap"
assert not (set(TTE.vehicle_id) & set(LAB["test"].vehicle_id)), "train/test vehicle overlap"
if args.quick < 1.0:
    keep = np.random.default_rng(123).choice(TTE.vehicle_id.unique(), int(args.quick * TTE.vehicle_id.nunique()), replace=False)
    TTE = TTE[TTE.vehicle_id.isin(keep)].reset_index(drop=True)
    RO["train"] = RO["train"][RO["train"].vehicle_id.isin(keep)].reset_index(drop=True)
# ---------- optional split-level scale alignment (uses unlabelled readouts only)
# The public splits carry a different multiplicative scale per variable.
# For each variable and each of validation/test, the factor is the median over
# age bins (time_step in [20, 300), width 20) of the ratio of median
# value/time_step in that split to the same quantity in train. Readouts of that
# split are divided by the factor. No labels are used.
def scale_factors(ref, df, cols, lo=20, hi=300, width=20):
    out = {}
    for c in cols:
        rs = []
        for a in range(lo, hi, width):
            r0 = ref[(ref.time_step >= a) & (ref.time_step < a + width)]
            r1 = df[(df.time_step >= a) & (df.time_step < a + width)]
            x0 = (r0[c] / r0.time_step); x0 = x0[x0 > 0]
            x1 = (r1[c] / r1.time_step); x1 = x1[x1 > 0]
            if len(x0) >= 200 and len(x1) >= 200:
                rs.append(float(np.median(x1)) / float(np.median(x0)))
        out[c] = float(np.median(rs)) if len(rs) >= 3 else 1.0
    return out


if args.scale_norm == "split":
    SCALE = {}
    for s in ["validation", "test"]:
        fac = scale_factors(RO["train"], RO[s], FEAT)
        SCALE[s] = fac
        for c, v in fac.items():
            if v > 0:
                RO[s][c] = (RO[s][c] / v).astype("float32")
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(SCALE).to_csv(os.path.join(args.out, "scale_factors.csv"))
    log("split scale alignment: median factor val %.2f test %.2f" % (
        np.median(list(SCALE["validation"].values())), np.median(list(SCALE["test"].values()))))
log("train trucks %d (events %d) | val %d | test %d | %d raw features" % (
    len(TTE), int(TTE.in_study_repair.sum()), len(LAB["validation"]), len(LAB["test"]), len(FEAT)))


class Split:
    """Sorted readouts of one split with per-truck index."""

    def __init__(self, df, spec):
        df = df.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
        self.X = df[FEAT].to_numpy(np.float32)
        self.t = df.time_step.to_numpy(np.float32)
        v = df.vehicle_id.to_numpy()
        self.starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
        self.n = np.diff(np.r_[self.starts, len(df)])
        self.vid = v[self.starts]
        self.spec = spec.set_index("vehicle_id").loc[self.vid, SPEC_COLS].to_numpy(np.float32)


S = {s: Split(RO[s], SPECS[s]) for s in RO}
del RO
HIST_IDX = {v: [i for i, c in enumerate(FEAT) if var_of(c) == v] for v in HIST_VARS}
WINDOWS = (5, 20)


def window_slopes(X, t, start, g, w, chunk=4000):
    out = np.full((len(g), X.shape[1]), np.nan, np.float32)
    for a in range(0, len(g), chunk):
        gg = g[a:a + chunk]; ss = start[a:a + chunk]
        idx = gg[:, None] - np.arange(w)[None, ::-1]
        m = idx >= ss[:, None]
        idxc = np.where(m, idx, gg[:, None])
        tw = t[idxc].astype(np.float64); xw = X[idxc].astype(np.float64)
        mf = m.astype(np.float64); cnt = mf.sum(1)
        tb = (tw * mf).sum(1) / cnt
        dt = (tw - tb[:, None]) * mf
        den = (dt ** 2).sum(1)
        xm = np.where(np.isnan(xw), 0, xw)
        xb = (xm * mf[:, :, None]).sum(1) / cnt[:, None]
        num = (dt[:, :, None] * (xm - xb[:, None, :])).sum(1)
        sl = num / np.where(den > 0, den, np.nan)[:, None]
        sl[cnt < 3] = np.nan
        out[a:a + chunk] = sl.astype(np.float32)
    return out


def build_features(sp, rows, local):
    """rows: truck positions; local: cut-off position within truck (inclusive)."""
    s = sp.starts[rows]; g = s + local; gp = s + np.maximum(local - 1, 0)
    X, t = sp.X, sp.t
    last, prev, first = X[g], X[gp], X[s]
    dtp = t[g] - t[gp]; dta = t[g] - t[s]
    with np.errstate(all="ignore"):
        dprev = (last - prev) / np.where(dtp > 0, dtp, np.nan)[:, None]
        dall = (last - first) / np.where(dta > 0, dta, np.nan)[:, None]
        props, tots = [], []
        for v, cols in HIST_IDX.items():
            tot = last[:, cols].sum(1, keepdims=True)
            props.append(last[:, cols] / np.where(tot > 0, tot, np.nan)); tots.append(tot)
    slopes = [window_slopes(X, t, s, g, w) for w in WINDOWS]
    meta = np.column_stack([t[g], local + 1, dta / np.maximum(local, 1)]).astype(np.float32)
    F = np.hstack([meta, last, dprev, dall] + props + tots + slopes + [sp.spec[rows]]).astype(np.float32)
    return F


FNAMES = (["t_now", "n_readouts", "gap_mean"] + ["last_" + c for c in FEAT] + ["dprev_" + c for c in FEAT]
          + ["dall_" + c for c in FEAT] + ["prop_" + FEAT[i] for v in HIST_VARS for i in HIST_IDX[v]]
          + ["tot_" + v for v in HIST_VARS] + ["sl%d_%s" % (w, c) for w in WINDOWS for c in FEAT] + SPEC_COLS)
CAT_IDX = [FNAMES.index(c) for c in SPEC_COLS]
assert len(FNAMES) == 3 + 3 * len(FEAT) + sum(len(v) for v in HIST_IDX.values()) + len(HIST_VARS) + len(WINDOWS) * len(FEAT) + len(SPEC_COLS)


def remaining_to_class(r):
    return np.select([r <= 6, r <= 12, r <= 24, r <= 48], [4, 3, 2, 1], 0)


TTE_I = TTE.set_index("vehicle_id")


def train_samples(strategy, seed, k=None):
    sp = S["train"]; r = np.random.default_rng(seed)
    if strategy == "last":
        rows = np.arange(len(sp.vid)); local = sp.n - 1
    else:
        k = k or args.k_cuts
        rows = np.repeat(np.arange(len(sp.vid)), k)
        local = np.floor(r.random(len(rows)) * sp.n[rows]).astype(int)
        key = rows.astype(np.int64) * 10000 + local
        _, u = np.unique(key, return_index=True)
        rows, local = rows[u], local[u]
    F = build_features(sp, rows, local)
    lab = TTE_I.loc[sp.vid[rows]]
    rem = lab.length_of_study_time_step.to_numpy(np.float64) - sp.t[sp.starts[rows] + local]
    ev = lab.in_study_repair.to_numpy().astype(bool)
    if strategy == "last":   # leaders' labelling: censored trucks are treated as healthy (class 0)
        y = np.where(ev, remaining_to_class(rem), 0)
    else:                    # censoring-correct labelling: unknown (-1) when censored within 48
        y = np.where(ev, remaining_to_class(rem), np.where(rem > 48, 0, -1))
    return dict(F=F, y=y.astype(int), rem=rem, ev=ev, vid=sp.vid[rows], local=local, rows=rows)


def eval_samples(split):
    sp = S[split]; rows = np.arange(len(sp.vid))
    F = build_features(sp, rows, sp.n - 1)
    y = LAB[split].set_index("vehicle_id").loc[sp.vid, "class_label"].to_numpy(int)
    return dict(F=F, y=y, vid=sp.vid, rows=rows, local=sp.n - 1)


log("building validation/test features")
VAL = eval_samples("validation"); TEST = eval_samples("test")
assert VAL["F"].shape[1] == len(FNAMES), (VAL["F"].shape, len(FNAMES))
yv, yt = VAL["y"], TEST["y"]
log("feature dim %d | val classes %s | test classes %s" % (VAL["F"].shape[1], np.bincount(yv, minlength=5).tolist(),
                                                           np.bincount(yt, minlength=5).tolist()))
pd.DataFrame([dict(policy="always-%d" % k, val_cost=float(COST[yv, k].sum()), test_cost=float(COST[yt, k].sum()))
              for k in CLASSES]).to_csv(os.path.join(OUT, "trivial_baselines.csv"), index=False)


# ------------------------------------------------------------------ models
def lgb_params(seed, obj, ncls=None):
    p = dict(objective=obj, learning_rate=0.03, num_leaves=31, min_child_samples=40, feature_fraction=0.4,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, num_threads=args.threads, verbose=-1, seed=seed,
             max_bin=127)
    if ncls:
        p["num_class"] = ncls
    return p


def lgb_fit(X, y, seed, obj, ncls=None, rounds=500, weight=None):
    import lightgbm as lgb
    ds = lgb.Dataset(X, y, weight=weight, categorical_feature=CAT_IDX, free_raw_data=True)
    return lgb.train(lgb_params(seed, obj, ncls), ds, num_boost_round=rounds)


def hazards_to_P(h):
    h = np.clip(h, 1e-6, 1 - 1e-6)
    s = np.cumprod(1 - h, axis=1)
    P = np.column_stack([s[:, 3], s[:, 2] * h[:, 3], s[:, 1] * h[:, 2], s[:, 0] * h[:, 1], h[:, 0]])
    return P / P.sum(1, keepdims=True)


def m_lgb_mc(tr, seed):
    k = tr["y"] >= 0
    m = lgb_fit(tr["F"][k], tr["y"][k], seed, "multiclass", 5)
    return lambda F: m.predict(F), m


def m_lgb_2stage(tr, seed):
    k = tr["y"] >= 0
    m1 = lgb_fit(tr["F"][k], (tr["y"][k] > 0).astype(int), seed, "binary")
    p = tr["y"] > 0
    m2 = lgb_fit(tr["F"][p], tr["y"][p] - 1, seed, "multiclass", 4, rounds=300)

    def pred(F):
        q = m1.predict(F); Q = m2.predict(F)
        return np.column_stack([1 - q, q[:, None] * Q])
    return pred, m1


def person_period(tr):
    rem, ev = tr["rem"], tr["ev"]
    I, J, Y = [], [], []
    for j in range(4):
        at_risk = np.ones(len(rem), bool) if j == 0 else rem > LOWER[j]
        lab = np.where(rem > UPPER[j], 0, np.where(ev, 1, -1))
        keep = at_risk & (lab >= 0)
        idx = np.flatnonzero(keep)
        I.append(idx); J.append(np.full(len(idx), j)); Y.append(lab[keep])
    return np.concatenate(I), np.concatenate(J), np.concatenate(Y)


def m_lgb_hazard(tr, seed):
    I, J, Y = person_period(tr)
    X = np.hstack([tr["F"][I], J[:, None].astype(np.float32)])
    m = lgb_fit(X, Y, seed, "binary", rounds=600)
    del X

    def pred(F):
        h = np.column_stack([m.predict(np.hstack([F, np.full((len(F), 1), j, np.float32)])) for j in range(4)])
        return hazards_to_P(h)
    return pred, m


def m_xgb(tr, seed):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                          tree_method="hist", n_jobs=args.threads, random_state=seed, objective="multi:softprob")
    y = tr["y"]; present = np.unique(y)
    m.fit(tr["F"], np.searchsorted(present, y))

    def pred(F):
        P = np.zeros((len(F), 5)); P[:, present] = m.predict_proba(F); return P
    return pred, m


def m_cat(tr, seed):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.05, loss_function="MultiClass",
                           thread_count=args.threads, random_seed=seed, verbose=0)
    y = tr["y"]; present = np.unique(y)
    m.fit(tr["F"], np.searchsorted(present, y))

    def pred(F):
        P = np.zeros((len(F), 5)); P[:, present] = m.predict_proba(F); return P
    return pred, m


# ---------- GRU discrete-time hazard model (censoring-aware NLL)
GRU_L = 16


def gru_prep():
    tr = S["train"].X
    Z = np.sign(tr) * np.log1p(np.abs(tr))
    mu = np.nanmean(Z, 0); sd = np.nanstd(Z, 0) + 1e-6
    for s in S.values():
        Zs = (np.sign(s.X) * np.log1p(np.abs(s.X)) - mu) / sd
        s.Xn = np.nan_to_num(Zs, nan=0.0).astype(np.float32)
    allspec = np.vstack([s.spec for s in S.values()])
    cats = [np.unique(allspec[:, j]) for j in range(allspec.shape[1])]
    for s in S.values():
        s.onehot = np.hstack([(s.spec[:, [j]] == c[None, :]).astype(np.float32) for j, c in enumerate(cats)])


def build_seq(sp, rows, local, L=None):
    L = L or GRU_L
    s = sp.starts[rows]; g = s + local; F = sp.Xn.shape[1]
    out = np.zeros((len(g), L, F + 3), np.float32)
    for k in range(L):
        idx = g - (L - 1 - k); valid = idx >= s; idxc = np.where(valid, idx, g)
        out[:, k, :F] = sp.Xn[idxc] * valid[:, None]
        prv = np.maximum(idxc - 1, s)
        dt = np.where(valid & (idxc > s), sp.t[idxc] - sp.t[prv], 0)
        out[:, k, F] = np.log1p(np.maximum(dt, 0)) / 3
        out[:, k, F + 1] = np.where(valid, (sp.t[g] - sp.t[idxc]) / 50.0, 0)
        out[:, k, F + 2] = valid
    stat = np.column_stack([sp.onehot[rows], np.log1p(local + 1) / 5, sp.t[g] / 300.0]).astype(np.float32)
    return out, stat


def m_gru(tr, seed, split_for_pred=None):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(args.threads)
    Xs, Zs = build_seq(S["train"], tr["rows"], tr["local"])
    rem, ev = tr["rem"], tr["ev"]
    nsurv = (rem[:, None] > UPPER[None, :]).sum(1)
    evj = np.where(ev & (rem <= 48), np.searchsorted(UPPER, rem, side="left"), -1)

    class Net(nn.Module):
        def __init__(s, fin, fz, h=64):
            super().__init__()
            s.gru = nn.GRU(fin, h, batch_first=True)
            s.head = nn.Sequential(nn.Linear(h + fz, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 4))

        def forward(s, x, z):
            _, hN = s.gru(x)
            return s.head(torch.cat([hN[-1], z], 1))

    net = Net(Xs.shape[2], Zs.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt, Zt = torch.from_numpy(Xs), torch.from_numpy(Zs)
    ns, ej = torch.from_numpy(nsurv), torch.from_numpy(evj)
    ar = torch.arange(4)[None, :]
    n = len(Xs); bs = 1024
    for ep in range(args.gru_epochs):
        net.train(); perm = torch.randperm(n); tot = 0.0
        for a in range(0, n, bs):
            b = perm[a:a + bs]
            l = net(Xt[b], Zt[b])
            ls = torch.nn.functional.logsigmoid
            surv = (ls(-l) * (ar < ns[b][:, None]).float()).sum(1)
            e = ej[b]; has = (e >= 0)
            evt = torch.where(has, ls(l.gather(1, e.clamp(min=0)[:, None]).squeeze(1)), torch.zeros(len(b)))
            loss = -(surv + evt).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        log("    gru seed %d epoch %d loss %.4f" % (seed, ep, tot / n))
    net.eval()

    def pred_split(split):
        sp = S[split]; rows = np.arange(len(sp.vid))
        X, Z = build_seq(sp, rows, sp.n - 1)
        with torch.no_grad():
            h = torch.sigmoid(net(torch.from_numpy(X), torch.from_numpy(Z))).numpy()
        return hazards_to_P(h)
    return pred_split, net



# ---------- 1D-ResNet discrete-time hazard models (censoring-aware landmark likelihood)
# Backbone as in Sung et al. (2026); unlike their labelling, every random cut of a
# never-repaired truck contributes the intervals it is known to survive.
# Variant "+EC" adds a censoring-aware expected-cost term on the hazard-implied
# window probabilities: for a known window y it is sum_k P_k C[y,k]; for a cut of
# a censored truck the unknown window is averaged over the windows still possible,
# weighted by the model's own (detached) probabilities. Loss = NLL + LAMBDA_EC * EC / 10.
RESNET_L = 48
LAMBDA_EC = 1.0
RESNET_MAX_EPOCHS = 30
RESNET_PATIENCE = 5


def _resnet_fit(tr, seed, lam):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(args.threads)
    Xs, Zs = build_seq(S["train"], tr["rows"], tr["local"], RESNET_L)
    rem, ev = tr["rem"], tr["ev"]
    nsurv = (rem[:, None] > UPPER[None, :]).sum(1)
    evj = np.where(ev & (rem <= 48), np.searchsorted(UPPER, rem, side="left"), -1)
    known = ev | (rem > 48)
    ycls = np.where(rem > 48, 0, remaining_to_class(rem))
    # windows still possible for a censored cut: classes whose window upper bound exceeds rem
    upper_of_class = np.array([np.inf, 48, 24, 12, 6])
    poss = np.where(known[:, None], np.eye(5, dtype=np.float32)[ycls], (upper_of_class[None, :] > rem[:, None]).astype(np.float32))

    class Block(nn.Module):
        def __init__(s, cin, c):
            super().__init__()
            s.b = nn.Sequential(nn.Conv1d(cin, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU(),
                                nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
                                nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c))
            s.sc = nn.Sequential(nn.Conv1d(cin, c, 1), nn.BatchNorm1d(c))

        def forward(s, x):
            return torch.relu(s.b(x) + s.sc(x))

    class Net(nn.Module):
        def __init__(s, fin, fz, c=64):
            super().__init__()
            s.body = nn.Sequential(Block(fin, c), Block(c, 2 * c), Block(2 * c, 2 * c))
            s.head = nn.Sequential(nn.Linear(2 * c + fz, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 4))

        def forward(s, x, z):
            h = s.body(x.transpose(1, 2)).mean(2)
            return s.head(torch.cat([h, z], 1))

    def probs_t(logit):
        h = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
        sv = torch.cumprod(1 - h, 1)
        return torch.stack([sv[:, 3], sv[:, 2] * h[:, 3], sv[:, 1] * h[:, 2], sv[:, 0] * h[:, 1], h[:, 0]], 1)

    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    net = Net(Xs.shape[2], Zs.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Zt = torch.from_numpy(Xs), torch.from_numpy(Zs)
    ns, ej = torch.from_numpy(nsurv).to(dev), torch.from_numpy(evj).to(dev)
    PO = torch.from_numpy(poss).to(dev)
    C = torch.tensor(COST, dtype=torch.float32, device=dev)
    ar = torch.arange(4, device=dev)[None, :]
    n = len(Xs); bs = 512
    ls = torch.nn.functional.logsigmoid
    # early stopping on validation log-loss of the 5-class window probabilities (no test data)
    spv = S['validation']; Xv, Zv = build_seq(spv, np.arange(len(spv.vid)), spv.n - 1, RESNET_L)
    yv = torch.from_numpy(LAB['validation'].set_index('vehicle_id').loc[spv.vid, 'class_label'].to_numpy().astype(np.int64)).to(dev)
    import copy
    best_nll, best_state, best_ep, bad = np.inf, None, -1, 0
    for ep in range(RESNET_MAX_EPOCHS):
        net.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            bd = b.to(dev)
            l = net(Xt[b].to(dev), Zt[b].to(dev))
            surv = (ls(-l) * (ar < ns[bd][:, None]).float()).sum(1)
            e = ej[bd]; has = (e >= 0)
            evt = torch.where(has, ls(l.gather(1, e.clamp(min=0)[:, None]).squeeze(1)), torch.zeros(len(b), device=dev))
            loss = -(surv + evt).mean()
            if lam > 0:
                P = probs_t(l)
                w = PO[bd] * P.detach(); w = w / w.sum(1, keepdim=True).clamp(min=1e-12)
                ec = ((w @ C) * P).sum(1)          # E_y~w [ sum_k P_k C[y,k] ]
                loss = loss + lam * ec.mean() / 10.0
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        net.eval(); pv = []
        with torch.no_grad():
            for i in range(0, len(Xv), 2048):
                pv.append(probs_t(net(torch.from_numpy(Xv[i:i + 2048]).to(dev), torch.from_numpy(Zv[i:i + 2048]).to(dev))))
            vnll = float(-torch.log(torch.cat(pv).gather(1, yv[:, None]).clamp(min=1e-9)).mean())
        log("    resnet(lam=%.1f) seed %d epoch %d loss %.4f | val nll %.4f" % (lam, seed, ep, tot / n, vnll))
        if vnll < best_nll - 1e-4:
            best_nll, best_state, best_ep, bad = vnll, copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= RESNET_PATIENCE:
                break
    net.load_state_dict(best_state); net.eval()
    log("    resnet(lam=%.1f) seed %d: best epoch %d, val nll %.4f" % (lam, seed, best_ep, best_nll))

    def pred_split(split):
        sp = S[split]; rows = np.arange(len(sp.vid))
        X, Z = build_seq(sp, rows, sp.n - 1, RESNET_L)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + 2048]).to(dev), torch.from_numpy(Z[i:i + 2048]).to(dev))).cpu().numpy())
        return hazards_to_P(np.vstack(out))
    return pred_split, net


def m_resnet_h(tr, seed):
    return _resnet_fit(tr, seed, 0.0)


def m_resnet_ec(tr, seed):
    return _resnet_fit(tr, seed, LAMBDA_EC)


MODELS = {
    # name: (fit function, training-sample strategy, label note)
    "LGB multiclass (random cuts)": (m_lgb_mc, "random"),
    "LGB two-stage (random cuts)": (m_lgb_2stage, "random"),
    "LGB discrete hazard (random cuts)": (m_lgb_hazard, "random"),
    "LGB two-stage (last, censored=0) [Kim-style]": (m_lgb_2stage, "last"),
    "XGBoost (last, censored=0) [Dimidov-style]": (m_xgb, "last"),
    "CatBoost (last, censored=0) [Dimidov-style]": (m_cat, "last"),
    "GRU discrete hazard (random cuts)": (m_gru, "random"),
    "ResNet hazard (random cuts)": (m_resnet_h, "random"),
    "ResNet hazard + censored expected cost (random cuts)": (m_resnet_ec, "random"),
}
DEEP = (m_gru, m_resnet_h, m_resnet_ec)
if args.gru_only:
    MODELS = {k: v for k, v in MODELS.items() if v[0] in DEEP}
elif args.models != "all":
    keep = [s.strip() for s in args.models.split(";")]
    MODELS = {k: v for k, v in MODELS.items() if any(s in k for s in keep)}


# ------------------------------------------------------------------ calibration / decisions
def logits(P):
    return np.log(np.clip(P, 1e-12, 1))


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def fit_bcts(P, y):
    z = logits(P)

    def nll(p):
        q = softmax(z / np.exp(p[0]) + np.r_[0, p[1:]])
        return -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)).mean() + 1e-3 * np.sum(p[1:] ** 2)
    res = minimize(nll, np.zeros(5), method="L-BFGS-B")
    return res.x


def apply_bcts(P, p):
    return softmax(logits(P) / np.exp(p[0]) + np.r_[0, p[1:]])


def prior_shift(P, src, tgt):
    W = P * (np.asarray(tgt) / np.clip(src, 1e-12, None)); return W / W.sum(1, keepdims=True)


def em_prior(P, src, iters=500, tol=1e-8):
    pi = src.copy()
    for _ in range(iters):
        new = prior_shift(P, src, pi).mean(0)
        if np.abs(new - pi).max() < tol:
            break
        pi = new
    return pi


def bayes(P, a=1.0):
    W = P.copy(); W[:, 1:] *= a; W /= W.sum(1, keepdims=True)
    return np.argmin(W @ COST, axis=1)


AGRID = np.logspace(-2.5, 1.5, 81)


def tune_a(P, y):
    costs = [per_truck_cost(y, bayes(P, a)).sum() for a in AGRID]
    best = np.min(costs)
    ok = [a for a, c in zip(AGRID, costs) if c <= best]   # middle of the flat optimum for stability
    return float(np.exp(np.mean(np.log(ok))))


# a policy = fit(Pcal, ycal) -> predictor(Ptarget) returning (yhat, Pcal_target)
def pol_argmax(Pc, yc):
    return lambda P: (P.argmax(1), P)


def pol_bayes(Pc, yc):
    return lambda P: (bayes(P), P)


def pol_tuned(Pc, yc):
    a = tune_a(Pc, yc); return lambda P: (bayes(P, a), P)


def pol_bcts(Pc, yc):
    p = fit_bcts(Pc, yc); return lambda P: (bayes(apply_bcts(P, p)), apply_bcts(P, p))


def pol_bcts_tuned(Pc, yc):
    p = fit_bcts(Pc, yc); Q = apply_bcts(Pc, p); a = tune_a(Q, yc)
    return lambda P: (bayes(apply_bcts(P, p), a), apply_bcts(P, p))


def pol_bcts_mlls(Pc, yc):
    p = fit_bcts(Pc, yc); src = apply_bcts(Pc, p).mean(0)

    def f(P):
        Q = apply_bcts(P, p); pi = em_prior(Q, src); Q2 = prior_shift(Q, src, pi)
        return bayes(Q2), Q2
    return f


POLICIES = {"argmax (raw)": (pol_argmax, False), "Bayes (raw)": (pol_bayes, False),
            "Bayes, tuned odds (val)": (pol_tuned, True), "BCTS(val) + Bayes": (pol_bcts, True),
            "BCTS(val) + Bayes, tuned odds": (pol_bcts_tuned, True),
            "BCTS(val) + MLLS(target) + Bayes": (pol_bcts_mlls, True)}
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(yv)), yv))


def run_policy(fn, Pv, Pt):
    """Cross-fitted predictions on validation; test with calibrator fitted on all validation."""
    yhat_v = np.zeros(len(yv), int); Qv = np.zeros_like(Pv)
    for tr, te in FOLDS:
        f = fn(Pv[tr], yv[tr]); yhat_v[te], Qv[te] = f(Pv[te])
    f = fn(Pv, yv); yhat_t, Qt = f(Pt)
    return yhat_v, Qv, yhat_t, Qt


ROWS = []
YHAT = {}       # (model, seedtag, policy) -> (yhat_v, yhat_t)
PROBS = {}      # (model, seedtag) -> (Pv, Pt)


def evaluate_probs(model, seedtag, Pv, Pt):
    PROBS[(model, seedtag)] = (Pv, Pt)
    for pname, (fn, uses_val) in POLICIES.items():
        try:
            yhv, Qv, yht, Qt = run_policy(fn, Pv, Pt)
        except Exception as e:
            log("   policy %s failed: %s" % (pname, e)); continue
        YHAT[(model, seedtag, pname)] = (yhv, yht)
        row = dict(model=model, seed=seedtag, policy=pname, uses_val_labels=uses_val)
        row.update(metrics(yv, yhv, Qv if uses_val else Pv, "val_"))
        row.update(metrics(yt, yht, Qt, "test_"))
        lo, hi = boot_ci(per_truck_cost(yt, yht), n=1000)
        row.update(test_ci_lo=lo, test_ci_hi=hi)
        ROWS.append(row)


def save_rows():
    pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "all_runs.csv"), index=False)


# ------------------------------------------------------------------ main loop
SHAP_MODELS = {}
need_gru = any(v[0] in DEEP for v in MODELS.values())
if args.gru_only:
    gru_prep()
cache_samples = {}
for seed in range(args.seeds):
    for strat in ("random", "last"):
        if not any(v[1] == strat for v in MODELS.values()):
            continue
        log("seed %d: building %s training samples" % (seed, strat))
        cache_samples[strat] = train_samples(strat, 1000 + seed)
        tr = cache_samples[strat]
        log("   %d samples, label counts %s" % (len(tr["y"]), dict(zip(*np.unique(tr["y"], return_counts=True)))))
        for name, (fn, st) in MODELS.items():
            if st != strat:
                continue
            if fn in DEEP and (seed >= args.gru_seeds or not args.gru_only):
                continue
            log("seed %d: training %s" % (seed, name))
            t1 = time.time()
            try:
                if fn in DEEP:
                    pred_split, _ = fn(tr, seed)
                    Pv, Pt = pred_split("validation"), pred_split("test")
                else:
                    pred, mdl = fn(tr, seed)
                    Pv, Pt = pred(VAL["F"]), pred(TEST["F"])
                    if name == "LGB two-stage (random cuts)":
                        SHAP_MODELS[seed] = mdl
            except Exception as e:
                log("   FAILED %s: %s\n%s" % (name, e, traceback.format_exc())); continue
            np.savez_compressed(os.path.join(OUT, "probs", "%s__seed%d.npz" % (name.split(" [")[0].replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("=", ""), seed)), Pv=Pv, Pt=Pt)
            if args.gru_only:
                log("   saved GRU probs seed %d (%.0fs)" % (seed, time.time() - t1)); continue
            evaluate_probs(name, str(seed), Pv, Pt)
            r = [x for x in ROWS if x["model"] == name and x["seed"] == str(seed)]
            best = min(r, key=lambda x: x["val_cost"])
            log("   done in %.0fs | AUC48 val %.3f test %.3f | best-by-val policy '%s': val %.0f test %.0f" % (
                time.time() - t1, r[0]["val_auc48"], r[0]["test_auc48"], best["policy"], best["val_cost"], best["test_cost"]))
            save_rows()

if args.gru_only:
    log("==== GRU-only DONE"); sys.exit(0)

# GRU in a separate process (avoids the LightGBM/PyTorch OpenMP deadlock on macOS)
if need_gru:
    log("launching deep-model subprocess")
    rc = subprocess.call([sys.executable] + sys.argv + ["--gru-only"])
    log("deep-model subprocess exit code %d" % rc)
    for gname, sd in [(k, s) for k, v in MODELS.items() if v[0] in DEEP for s in range(min(args.seeds, args.gru_seeds))]:
        f = os.path.join(OUT, "probs", "%s__seed%d.npz" % (gname.split(" [")[0].replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("=", ""), sd))
        if os.path.exists(f):
            z = np.load(f); evaluate_probs(gname, str(sd), z["Pv"], z["Pt"])
            r = [x for x in ROWS if x["model"] == gname and x["seed"] == str(sd)]
            best = min(r, key=lambda x: x["val_cost"])
            log("   " + gname + " seed %d | AUC48 val %.3f test %.3f | best-by-val '%s': val %.0f test %.0f" % (sd, r[0]["val_auc48"], r[0]["test_auc48"], best["policy"], best["val_cost"], best["test_cost"]))
    save_rows()

# seed ensembles
log("seed-ensembles")
for name in MODELS:
    ks = [k for k in PROBS if k[0] == name and k[1] != "ens"]
    if not ks:
        continue
    Pv = np.mean([PROBS[k][0] for k in ks], 0); Pt = np.mean([PROBS[k][1] for k in ks], 0)
    evaluate_probs(name, "ens", Pv, Pt)
save_rows()

# cross-model ensembles (pre-declared sets)
ENS_SETS = {
    "ENSEMBLE: censoring-aware (2-stage + hazard + GRU)": ["LGB two-stage (random cuts)", "LGB discrete hazard (random cuts)", "GRU discrete hazard (random cuts)"],
    "ENSEMBLE: all models": list(MODELS),
}
for ename, members in ENS_SETS.items():
    ms = [m for m in members if (m, "ens") in PROBS]
    if len(ms) < 2:
        continue
    Pv = np.mean([PROBS[(m, "ens")][0] for m in ms], 0); Pt = np.mean([PROBS[(m, "ens")][1] for m in ms], 0)
    evaluate_probs(ename, "ens", Pv, Pt)
save_rows()

# ------------------------------------------------------------------ summaries
R = pd.DataFrame(ROWS)
seedR = R[R.seed != "ens"]
agg = seedR.groupby(["model", "policy"]).agg(n_seeds=("seed", "nunique"), val_cost_mean=("val_cost", "mean"),
                                             val_cost_sd=("val_cost", "std"), test_cost_mean=("test_cost", "mean"),
                                             test_cost_sd=("test_cost", "std"), test_auc48_mean=("test_auc48", "mean"),
                                             test_far_mean=("test_far", "mean"), test_recall_mean=("test_fail_recall", "mean")).reset_index()
ens = R[R.seed == "ens"][["model", "policy", "val_cost", "test_cost", "test_ci_lo", "test_ci_hi", "test_auc48", "test_nll",
                          "test_fail_recall", "test_far", "test_bal_acc"] + ["test_rec_c%d" % k for k in CLASSES]]
ens = ens.rename(columns=lambda c: c if c in ("model", "policy") else "ens_" + c)
SUM = agg.merge(ens, on=["model", "policy"], how="outer").sort_values("ens_val_cost")
SUM.to_csv(os.path.join(OUT, "summary_by_model_policy.csv"), index=False)

# pre-declared selection: lowest cross-fitted validation cost among seed-ensembles
sel = R[R.seed == "ens"].sort_values("val_cost").iloc[0]
log("SELECTED (by cross-fitted val cost): %s | %s | val %.0f | test %.0f [%.0f, %.0f]" % (
    sel.model, sel.policy, sel.val_cost, sel.test_cost, sel.test_ci_lo, sel.test_ci_hi))
best_per_model = R[R.seed == "ens"].sort_values("val_cost").groupby("model").head(1)
best_per_model.to_csv(os.path.join(OUT, "best_policy_per_model.csv"), index=False)

# paired bootstrap: selected vs every other model's best-by-val policy (per-truck cost differences)
ct_sel = per_truck_cost(yt, YHAT[(sel.model, "ens", sel.policy)][1])
rng = np.random.default_rng(7); idx = rng.integers(0, len(yt), size=(args.n_boot, len(yt)))
pair = []
for _, b in best_per_model.iterrows():
    if b.model == sel.model:
        continue
    cb = per_truck_cost(yt, YHAT[(b.model, "ens", b.policy)][1]); d = ct_sel - cb
    bd = d[idx].sum(1)
    pair.append(dict(comparator=b.model, comparator_policy=b.policy, comparator_test_cost=float(cb.sum()),
                     delta_test_cost=float(d.sum()), ci_lo=float(np.percentile(bd, 2.5)), ci_hi=float(np.percentile(bd, 97.5)),
                     p_selected_not_better=float(np.mean(bd >= 0))))
    # seed-level Wilcoxon on the same policy
    a_ = seedR[(seedR.model == sel.model) & (seedR.policy == sel.policy)].set_index("seed").test_cost
    b_ = seedR[(seedR.model == b.model) & (seedR.policy == b.policy)].set_index("seed").test_cost
    common = a_.index.intersection(b_.index)
    if len(common) >= 3:
        try:
            pair[-1]["wilcoxon_p_seeds"] = float(wilcoxon(a_[common], b_[common]).pvalue)
        except Exception:
            pass
pd.DataFrame(pair).to_csv(os.path.join(OUT, "paired_bootstrap_vs_selected.csv"), index=False)

# ------------------------------------------------------------------ conformal + conformal risk control on selected probs
log("conformal analyses")
Pv_s, Pt_s = PROBS[(sel.model, "ens")]
yhv, Qv, yht, Qt = run_policy(pol_bcts, Pv_s, Pt_s)   # out-of-fold calibrated val probs; test calibrated on all val


def mondrian_q(P, y, alpha):
    q = np.full(5, np.inf)
    for k in CLASSES:
        s = np.sort(1 - P[y == k, k]); n = len(s)
        r = int(np.ceil((n + 1) * (1 - alpha)))
        if 1 <= r <= n:
            q[k] = s[r - 1]
    return q


crow, cov = [], []
for alpha in (0.05, 0.10, 0.20):
    q = mondrian_q(Qv, yv, alpha); Sset = (1 - Qt) <= q[None, :]
    yh = np.where(Sset.any(1), 4 - np.argmax(Sset[:, ::-1], axis=1), Qt.argmax(1))
    for k in CLASSES:
        m = yt == k
        cov.append(dict(alpha=alpha, cls=k, n=int(m.sum()), coverage=float(Sset[m, k].mean()), set_size=float(Sset[m].sum(1).mean())))
    crow.append(dict(method="Mondrian conformal, most-severe", alpha=alpha, **metrics(yt, yh, None, "test_")))
    # conformal risk control of the miss rate (binary failure-within-48 score)
    sv = 1 - Qv[:, 0]; st = 1 - Qt[:, 0]; pos = np.sort(sv[yv > 0]); npos = len(pos)
    lam = 0.0
    for cand in np.unique(sv):
        if (np.sum(pos < cand) + 1) / (npos + 1) <= alpha:
            lam = cand
    flag = st >= lam
    ecost = (Qt @ COST)[:, 1:]             # expected cost of predicting each failure class 1..4
    yh2 = np.where(flag, 1 + np.argmin(ecost, 1), 0)
    crow.append(dict(method="Conformal risk control (miss rate)", alpha=alpha, threshold=float(lam), **metrics(yt, yh2, None, "test_")))
pd.DataFrame(cov).to_csv(os.path.join(OUT, "conformal_coverage.csv"), index=False)
pd.DataFrame(crow).to_csv(os.path.join(OUT, "conformal_decisions.csv"), index=False)

# calibration quality (binary failure within 48): raw vs BCTS on test
cal_rows = []
for tag, P in (("raw", Pt_s), ("BCTS(val)", Qt)):
    p = 1 - P[:, 0]; yb = (yt > 0).astype(int)
    bins = np.quantile(p, np.linspace(0, 1, 11)); bi = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = sum(abs(p[bi == b].mean() - yb[bi == b].mean()) * np.mean(bi == b) for b in range(10) if (bi == b).any())
    cal_rows.append(dict(probs=tag, test_nll=float(log_loss(yt, np.clip(P, 1e-9, 1), labels=CLASSES)),
                         brier_fail48=float(np.mean((p - yb) ** 2)), ece_fail48=float(ece), mean_pred=float(p.mean()), base_rate=float(yb.mean())))
pd.DataFrame(cal_rows).to_csv(os.path.join(OUT, "calibration.csv"), index=False)

# ------------------------------------------------------------------ subgroup audit of the selected policy
yhs = YHAT[(sel.model, "ens", sel.policy)][1]
spec_t = S["test"].spec; sub = []
for j, sc in enumerate(SPEC_COLS):
    for cat in np.unique(spec_t[:, j]):
        m = spec_t[:, j] == cat
        if m.sum() < 200:
            continue
        y_, h_ = yt[m], yhs[m]
        sub.append(dict(spec=sc, category=int(cat), n=int(m.sum()), n_fail=int((y_ > 0).sum()),
                        cost_per_truck=float(per_truck_cost(y_, h_).mean()),
                        fail_recall=float(np.mean(h_[y_ > 0] > 0)) if (y_ > 0).any() else np.nan,
                        far=float(np.mean(h_[y_ == 0] > 0))))
pd.DataFrame(sub).to_csv(os.path.join(OUT, "subgroup_audit_selected.csv"), index=False)

# ------------------------------------------------------------------ SHAP stability (two-stage stage-1 model)
shap_imp = {}
try:
    log("SHAP stability")
    groups = {}
    for i, n in enumerate(FNAMES):
        if n in SPEC_COLS:
            g = n
        elif n in ("t_now", "n_readouts", "gap_mean"):
            g = "time/meta"
        else:
            g = var_of(n.split("_", 1)[1]) if not n.startswith("tot_") else n.split("_", 1)[1]
        groups.setdefault(g, []).append(i)
    for s_, mdl in SHAP_MODELS.items():
        C = mdl.predict(TEST["F"], pred_contrib=True)[:, :-1]
        shap_imp[s_] = pd.Series({g: float(np.abs(C[:, ix].sum(1)).mean()) for g, ix in groups.items()})
    IMP = pd.DataFrame(shap_imp); IMP.to_csv(os.path.join(OUT, "shap_grouped_importance.csv"))
    if IMP.shape[1] >= 2:
        taus = [kendalltau(IMP[a], IMP[b]).statistic for i, a in enumerate(IMP) for b in list(IMP)[i + 1:]]
        top5 = [set(IMP[c].nlargest(5).index) for c in IMP]
        jac = [len(a & b) / len(a | b) for i, a in enumerate(top5) for b in top5[i + 1:]]
        json.dump(dict(kendall_tau_mean=float(np.mean(taus)), kendall_tau_min=float(np.min(taus)),
                       top5_jaccard_mean=float(np.mean(jac))), open(os.path.join(OUT, "shap_stability.json"), "w"), indent=2)
except Exception as e:
    log("SHAP failed: %s" % e)

# ------------------------------------------------------------------ figures (no titles, per author preference)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
    B = best_per_model.sort_values("val_cost")
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(B) + 1.2))
    yy = np.arange(len(B))
    ax.errorbar(B.test_cost, yy, xerr=[B.test_cost - B.test_ci_lo, B.test_ci_hi - B.test_cost], fmt="o", color="#1f4e79", capsize=2, label="Test cost, seed-ensemble (95% CI)")
    ax.scatter(B.val_cost, yy, marker="x", color="#c55a11", label="Validation cost (cross-fitted)")
    for nm, v in SOTA.items():
        ax.axvline(v, ls=":", color="grey", lw=0.8)
    ax.axvline(float(COST[yt, 4].sum()), ls="--", color="grey", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([m + "\n" + p for m, p in zip(B.model, B.policy)], fontsize=6); ax.invert_yaxis()
    ax.set_xlabel("Total cost (lower is better); dotted: best published, dashed: always-class-4")
    ax.legend(frameon=False, fontsize=6, loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "figs", "fig_cost_by_model.png")); plt.close()

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for tag, P, col in (("raw", Pt_s, "#c55a11"), ("BCTS (validation)", Qt, "#1f4e79")):
        p = 1 - P[:, 0]; yb = (yt > 0).astype(int)
        bins = np.quantile(p, np.linspace(0, 1, 11)); bi = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
        ax.plot([p[bi == b].mean() for b in range(10)], [yb[bi == b].mean() for b in range(10)], "o-", ms=3, color=col, label=tag)
    lim = ax.get_xlim(); ax.plot([0, 1], [0, 1], ":", color="grey"); ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Predicted P(failure within 48)"); ax.set_ylabel("Observed frequency (test)"); ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figs", "fig_reliability.png")); plt.close()

    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    Qv_full = Qv
    cv = [per_truck_cost(yv, bayes(Qv_full, a)).sum() for a in AGRID]; ctst = [per_truck_cost(yt, bayes(Qt, a)).sum() for a in AGRID]
    ax.plot(AGRID, cv, color="#c55a11", label="validation (out-of-fold)"); ax.plot(AGRID, ctst, color="#1f4e79", label="test")
    ax.set_xscale("log"); ax.set_xlabel("Failure-odds multiplier a in the Bayes rule"); ax.set_ylabel("Total cost"); ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figs", "fig_cost_vs_odds.png")); plt.close()

    CV = pd.DataFrame(cov)
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for alpha, g in CV.groupby("alpha"):
        ax.plot(g.cls, g.coverage, "o-", ms=3, label="alpha = %.2f" % alpha); ax.axhline(1 - alpha, ls=":", color="grey", lw=0.7)
    ax.set_xlabel("True class"); ax.set_ylabel("Empirical coverage (test)"); ax.set_xticks(CLASSES); ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figs", "fig_conformal_coverage.png")); plt.close()

    if shap_imp:
        IMP = pd.DataFrame(shap_imp); o = IMP.mean(1).sort_values()
        fig, ax = plt.subplots(figsize=(3.8, 0.17 * len(o) + 0.8))
        ax.barh(o.index, o.values, xerr=IMP.loc[o.index].std(1) if IMP.shape[1] > 1 else None, color="#1f4e79")
        ax.set_xlabel("Mean |SHAP| (log-odds), mean ± sd over seeds"); plt.tight_layout()
        plt.savefig(os.path.join(OUT, "figs", "fig_shap_grouped.png")); plt.close()
except Exception as e:
    log("figures failed: %s" % e)

json.dump(dict(args=vars(args), runtime_s=time.time() - T0, selected=dict(model=sel.model, policy=sel.policy,
          val_cost=float(sel.val_cost), test_cost=float(sel.test_cost), test_ci=[float(sel.test_ci_lo), float(sel.test_ci_hi)])),
          open(os.path.join(OUT, "run_info.json"), "w"), indent=2)
log("==== DONE")
