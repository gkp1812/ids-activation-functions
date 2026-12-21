"""Builds all tables and statistics of the revised paper from runs/*/*.json. Usage: python analyze_revision.py"""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr
ACTS = ["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "ELU", "GELU", "Swish"]
NAME = {"LeakyReLU": "Leaky ReLU"}

def load(exp):
    R = []
    for f in sorted(glob.glob(f"runs/{exp}/*_*.json")):
        if os.path.basename(f).startswith(("meta", "transfer")): continue
        R.append(json.load(open(f)))
    return R

def get(R, act, fn):
    rs = sorted([r for r in R if r.get("act") == act], key=lambda r: r["seed"]); return np.array([fn(r) for r in rs], float)

def ms(v, s=100, d=2): return f"{np.mean(v)*s:.{d}f} ± {np.std(v, ddof=1)*s:.{d}f}"

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj

def boot_ci(d, B=10000, seed=1):
    r = np.random.default_rng(seed); idx = r.integers(0, len(d), (B, len(d))); m = d[idx].mean(1); return np.percentile(m, [2.5, 97.5])

def rank_biserial(d):
    d = d[d != 0]; r = pd.Series(np.abs(d)).rank().values; return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()) if len(d) else 0.0

def compare_to_ref(R, fn, ref="ReLU", acts=ACTS, scale=100):
    """Friedman over activations (seeds as blocks) and exact two-sided Wilcoxon signed-rank tests of each activation
    against the reference, Holm-adjusted within the family of 6 comparisons. Effect: mean paired difference
    (activation - reference) with a 95% percentile bootstrap CI over seeds, and matched-pairs rank-biserial r."""
    M = np.array([get(R, a, fn) for a in acts]); fr = friedmanchisquare(*M); i = acts.index(ref); rows = []
    for a in acts:
        if a == ref: continue
        d = M[acts.index(a)] - M[i]
        p = wilcoxon(M[acts.index(a)], M[i], method="exact" if np.all(d != 0) else "auto").pvalue if np.any(d != 0) else 1.0
        lo, hi = boot_ci(d)
        rows.append(dict(act=NAME.get(a, a), diff=d.mean() * scale, ci_lo=lo * scale, ci_hi=hi * scale, r_rb=rank_biserial(d), p_raw=p, ties=int((d == 0).sum())))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_raw.values)
    return dict(friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue), n=M.shape[1], table=T)

if __name__ == "__main__":
    pass
