
"""Adversarial split check: can a classifier tell readouts of two splits apart,
before and after per-variable scale alignment (Eq. 2)? Uses no labels."""
import glob, os, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
D = "2024-34-2/2024-34-2/data"
def load(s):
    f = [p for p in glob.glob(os.path.join(D, "*%s*operational*" % s)) if p.endswith(".csv")][0]
    return pd.read_csv(f)
RO = {s: load(s) for s in ["train", "validation", "test"]}
FEAT = [c for c in RO["train"].columns if c not in ("vehicle_id", "time_step")]
SF = pd.read_csv("results_v3/scale_factors.csv", index_col=0)
BINS = np.arange(20, 301, 20)
def sample(df, per_bin=1400, seed=0):
    # age-matched: the same number of readouts from every 20-step age bin in [20, 300)
    d = df[(df.time_step >= 20) & (df.time_step < 300)].copy()
    d["_b"] = np.digitize(d.time_step, BINS)
    return d.groupby("_b", group_keys=False).apply(lambda g: g.sample(n=min(per_bin, len(g)), random_state=seed)).drop(columns="_b")
def auc(a, b, rates=False):
    cols = FEAT + ["time_step"]
    X = pd.concat([a[cols], b[cols]]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1)
    return float(cross_val_score(m, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc").mean())
S = {s: sample(df) for s, df in RO.items()}
A = {"train": S["train"]}
for s in ["validation", "test"]:
    d = S[s].copy()
    for c in FEAT: d[c] = d[c] / SF.loc[c, s]
    A[s] = d
rows = []
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    rows.append((a + " vs " + b, auc(S[a], S[b]), auc(A[a], A[b])))
out = pd.DataFrame(rows, columns=["pair", "raw", "aligned"])
# univariate check: AUC of each single variable (rate per time step), |AUC-0.5|+0.5, median over variables
from sklearn.metrics import roc_auc_score
def uni(a, b):
    r = []
    for c in FEAT:
        x = np.r_[(a[c] / a.time_step).to_numpy(), (b[c] / b.time_step).to_numpy()]
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        ok = ~np.isnan(x)
        if ok.sum() > 1000:
            u = roc_auc_score(y[ok], x[ok]); r.append(max(u, 1 - u))
    return float(np.median(r)), float(np.mean(np.array(r) > 0.6))
out["uni_raw_median"], out["uni_aligned_median"], out["share_vars_auc_gt_0.6_raw"], out["share_vars_auc_gt_0.6_aligned"] = 0.0, 0.0, 0.0, 0.0
for i, (a, b) in enumerate([("train", "validation"), ("train", "test"), ("validation", "test")]):
    m0, s0 = uni(S[a], S[b]); m1, s1 = uni(A[a], A[b])
    out.loc[i, ["uni_raw_median", "uni_aligned_median", "share_vars_auc_gt_0.6_raw", "share_vars_auc_gt_0.6_aligned"]] = [m0, m1, s0, s1]
print(out.round(3).to_string(index=False)); out.to_csv("logs/adversarial_split_auc_script.csv", index=False)
