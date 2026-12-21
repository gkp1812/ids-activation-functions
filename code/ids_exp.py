"""Activation-function study for neural intrusion detection (revision version).

Datasets: NSL-KDD (5 classes) and UNSW-NB15 (10 classes), official train/test splits.
Model: NumPy MLP, softmax output, cross-entropy, Adam. Only NumPy/SciPy/pandas are needed.
Usage (examples):
  python ids_exp.py --dataset nsl --data DIR --out runs/nsl_main --acts all --seeds 0-9
  python ids_exp.py --dataset nsl --data DIR --out runs/nsl_lr --valsplit --lr 0.0003 --epochs 50 --patience 5
"""
import os, sys, json, time, argparse, platform
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np, pandas as pd
from scipy.special import erf

# ---------------------------------------------------------------- data
DOS = "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm".split()
PROBE = "ipsweep nmap portsweep satan mscan saint".split()
R2L = ("ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named "
       "snmpgetattack snmpguess xlock xsnoop worm").split()
U2R = "buffer_overflow loadmodule perl rootkit httptunnel ps sqlattack xterm".split()
NSL_CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]
NSL_MAP = {"normal": 0, **{a: 1 for a in DOS}, **{a: 2 for a in PROBE}, **{a: 3 for a in R2L}, **{a: 4 for a in U2R}}
UNSW_CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]


def _scale(Xtr, Xte, idx, log, scaling):
    Xtr = Xtr.copy(); Xte = Xte.copy()
    if log:
        Xtr[:, idx] = np.log1p(Xtr[:, idx]); Xte[:, idx] = np.log1p(Xte[:, idx])
    if scaling == "minmax":
        lo, hi = Xtr[:, idx].min(0), Xtr[:, idx].max(0); rng = np.where(hi - lo > 0, hi - lo, 1)
        Xtr[:, idx] = (Xtr[:, idx] - lo) / rng; Xte[:, idx] = np.clip((Xte[:, idx] - lo) / rng, 0, 1)
    elif scaling == "zscore":
        mu, sd = Xtr[:, idx].mean(0), Xtr[:, idx].std(0); sd = np.where(sd > 0, sd, 1)
        Xtr[:, idx] = (Xtr[:, idx] - mu) / sd; Xte[:, idx] = (Xte[:, idx] - mu) / sd
    return Xtr, Xte


def load(dataset, d, log=True, scaling="minmax"):
    """Returns dict with Xtr, ytr, Xte, yte, classes, numeric/binary masks, unseen flags, info.
    One-hot vocabularies are fitted on the training set only; unseen test categories become all-zero."""
    if dataset == "nsl":
        tr = pd.read_csv(f"{d}/KDDTrain+.txt", header=None); te = pd.read_csv(f"{d}/KDDTest+.txt", header=None)
        ytr = tr[41].map(NSL_MAP).values.astype(int); yte = te[41].map(NSL_MAP).values.astype(int)
        seen = set(tr[41].unique()); unseen = ~te[41].isin(seen).values
        test_type = te[41].values
        Ftr, Fte = tr.iloc[:, :41], te.iloc[:, :41]; cat = [1, 2, 3]; classes = NSL_CLASSES
    else:
        tr = pd.read_csv(f"{d}/UNSW_NB15_training-set.csv", encoding="utf-8-sig")
        te = pd.read_csv(f"{d}/UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
        cmap = {c: i for i, c in enumerate(UNSW_CLASSES)}
        ytr = tr.attack_cat.map(cmap).values.astype(int); yte = te.attack_cat.map(cmap).values.astype(int)
        unseen = np.zeros(len(te), bool); test_type = te.attack_cat.values
        drop = ["id", "attack_cat", "label"]
        Ftr, Fte = tr.drop(columns=drop), te.drop(columns=drop); cat = ["proto", "service", "state"]; classes = UNSW_CLASSES
    Dtr = pd.get_dummies(Ftr, columns=cat, dtype=float)
    Dte = pd.get_dummies(Fte, columns=cat, dtype=float).reindex(columns=Dtr.columns, fill_value=0.0)
    unseen_cats = {str(c): sorted(map(str, set(Fte[c]) - set(Ftr[c]))) for c in cat}
    num_cols = [c for c in Dtr.columns if c in Ftr.columns]
    idx = [list(Dtr.columns).index(c) for c in num_cols]
    Xtr = Dtr.values.astype(float); Xte = Dte.values.astype(float)
    binary = np.array([c in num_cols and set(np.unique(Ftr[c])) <= {0, 1} for c in Dtr.columns])
    numeric = np.array([c in num_cols for c in Dtr.columns])
    Xtr, Xte = _scale(Xtr, Xte, idx, log, scaling)
    mutable = (numeric & ~binary).astype(np.float32)   # numeric, non-binary features only
    info = dict(n_train=len(ytr), n_test=len(yte), n_features=Xtr.shape[1], n_numeric=int(numeric.sum()),
                n_binary=int(binary.sum()), n_mutable=int(mutable.sum()), unseen_categories=unseen_cats,
                train_counts=np.bincount(ytr, minlength=len(classes)).tolist(),
                test_counts=np.bincount(yte, minlength=len(classes)).tolist(), n_unseen_test=int(unseen.sum()))
    return dict(Xtr=Xtr.astype(np.float32), ytr=ytr, Xte=Xte.astype(np.float32), yte=yte, classes=classes,
                unseen=unseen, test_type=test_type, mutable=mutable, info=info, columns=[str(c) for c in Dtr.columns])


def val_split(y, frac=0.1, seed=12345):
    """Stratified hold-out from the training set (fixed seed, independent of the training seed)."""
    r = np.random.default_rng(seed); va = []
    for k in np.unique(y):
        i = np.where(y == k)[0]; r.shuffle(i); va.extend(i[:max(1, int(round(frac * len(i))))])
    va = np.sort(np.array(va)); tr = np.setdiff1d(np.arange(len(y)), va); return tr, va

# ---------------------------------------------------------------- activations
SQ2 = np.float32(np.sqrt(2.0)); SQ2PI = np.float32(np.sqrt(2 * np.pi)); C0 = np.float32(np.sqrt(2 / np.pi))
def sig(z): return 1 / (1 + np.exp(-np.clip(z, -60, 60)))
def gelu_tanh(z): return 0.5 * z * (1 + np.tanh(C0 * (z + 0.044715 * z ** 3)))
ACTS = {
    "Sigmoid": (lambda z: sig(z), lambda z: sig(z) * (1 - sig(z))),
    "Tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "ReLU": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(z.dtype)),
    "LeakyReLU": (lambda z: np.where(z > 0, z, 0.01 * z), lambda z: np.where(z > 0, 1, 0.01).astype(z.dtype)),
    "ELU": (lambda z: np.where(z > 0, z, np.expm1(np.minimum(z, 0))), lambda z: np.where(z > 0, 1, np.exp(np.minimum(z, 0))).astype(z.dtype)),
    "GELU": (lambda z: z * 0.5 * (1 + erf(z / SQ2)), lambda z: 0.5 * (1 + erf(z / SQ2)) + z * np.exp(-z * z / 2) / SQ2PI),
    "Swish": (lambda z: z * sig(z), lambda z: sig(z) + z * sig(z) * (1 - sig(z))),
}
HE_DEFAULT = ("ReLU", "LeakyReLU", "ELU", "GELU", "Swish")

# ---------------------------------------------------------------- model
class MLP:
    """Weights ~ N(0, gain/fan_in), biases = 0. init='default': gain 2 (He) on hidden layers for the
    ReLU family, GELU and Swish, gain 1 (LeCun) for Sigmoid/Tanh; output layer gain 1.
    init='he' or 'lecun' forces the same rule for every activation."""
    def __init__(s, sizes, act, rng, init="default"):
        s.act = act; s.f, s.df = ACTS[act]; s.W, s.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            hidden = i < len(sizes) - 2
            he = (act in HE_DEFAULT) if init == "default" else (init == "he")
            gain = 2.0 if (he and hidden) else 1.0
            s.W.append((rng.standard_normal((a, b)) * np.sqrt(gain / a)).astype(np.float32)); s.b.append(np.zeros(b, np.float32))
        s.m = [np.zeros_like(p) for p in s.W + s.b]; s.v = [np.zeros_like(p) for p in s.W + s.b]; s.t = 0
    def forward(s, X, f=None):
        f = f or s.f; s.zs, s.hs = [], [X]; h = X
        for W, b in zip(s.W[:-1], s.b[:-1]):
            z = h @ W + b; s.zs.append(z); h = f(z); s.hs.append(h)
        o = h @ s.W[-1] + s.b[-1]; s.logits = o; o = o - o.max(1, keepdims=True); p = np.exp(o); return p / p.sum(1, keepdims=True)
    def backward(s, P, y, g=None):
        n = len(y)
        if g is None: g = P.copy(); g[np.arange(n), y] -= 1; g /= n
        gW, gb = [None] * len(s.W), [None] * len(s.b)
        for i in range(len(s.W) - 1, -1, -1):
            gW[i] = s.hs[i].T @ g; gb[i] = g.sum(0); g = g @ s.W[i].T
            if i > 0: g = g * s.df(s.zs[i - 1])
        return gW, gb, g
    def step(s, gW, gb, lr, b1=0.9, b2=0.999, eps=1e-8):
        s.t += 1
        for k, (p, gr) in enumerate(zip(s.W + s.b, gW + gb)):
            s.m[k] = b1 * s.m[k] + (1 - b1) * gr; s.v[k] = b2 * s.v[k] + (1 - b2) * gr * gr
            mh = s.m[k] / (1 - b1 ** s.t); vh = s.v[k] / (1 - b2 ** s.t); p -= lr * mh / (np.sqrt(vh) + eps)
    def get(s): return [w.copy() for w in s.W], [b.copy() for b in s.b]
    def set(s, wb): s.W = [w.copy() for w in wb[0]]; s.b = [b.copy() for b in wb[1]]

# ---------------------------------------------------------------- metrics
def prf(y, p, K):
    P, R, F = [], [], []
    for k in range(K):
        tp = ((p == k) & (y == k)).sum(); fp = ((p == k) & (y != k)).sum(); fn = ((p != k) & (y == k)).sum()
        P.append(float(tp / (tp + fp)) if tp + fp else 0.0); R.append(float(tp / (tp + fn)) if tp + fn else 0.0)
        F.append(float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0)
    return P, R, F

def calib(P, y, bins=15):
    """ECE with equal-width bins on (0,1] (bin = (lo, hi]); empty bins are skipped (weight 0).
    ECE = sum_b (n_b/N) |acc_b - conf_b|. Also returns reliability-diagram data, NLL and multiclass Brier."""
    c = P.max(1); pr = P.argmax(1); edges = np.linspace(0, 1, bins + 1); e = 0.0; rel = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            a, cf = float((pr[m] == y[m]).mean()), float(c[m].mean()); e += m.mean() * abs(a - cf); rel.append([float(lo), float(hi), int(m.sum()), a, cf])
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())
    Y = np.zeros_like(P); Y[np.arange(len(y)), y] = 1; brier = float(((P - Y) ** 2).sum(1).mean())
    return dict(ece=float(e), nll=nll, brier=brier, reliability=rel)

def softmax_T(Z, T):
    o = Z / T; o = o - o.max(1, keepdims=True); p = np.exp(o); return p / p.sum(1, keepdims=True)

def fit_temperature(Z, y):
    from scipy.optimize import minimize_scalar
    f = lambda lt: -np.log(np.clip(softmax_T(Z, np.exp(lt))[np.arange(len(y)), y], 1e-12, 1)).mean()
    r = minimize_scalar(f, bounds=(-3, 3), method="bounded"); return float(np.exp(r.x))

def auroc(pos, neg):
    """Mann-Whitney AUROC: P(score_pos > score_neg) + 0.5 P(tie)."""
    from scipy.stats import rankdata
    s = np.concatenate([pos, neg]); r = rankdata(s); n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def latency(net, X, f=None, warm=3, reps=15):
    for _ in range(warm): net.forward(X, f)
    t = []
    for _ in range(reps):
        a = time.perf_counter(); net.forward(X, f); t.append(time.perf_counter() - a)
    return float(np.median(t) / len(X) * 1e6)   # ms per 1000 flows

# ---------------------------------------------------------------- attacks
def grad_objective(net, X, y, kind, normal=0):
    """Input gradient of the attacker's objective (to be increased).
    ce: cross-entropy of the true class. margin: max_{j!=y} z_j - z_y (untargeted).
    normal: z_normal - max_{j!=normal} z_j (targeted towards the normal class)."""
    P = net.forward(X); n = len(y)
    if kind == "ce":
        G = P.copy(); G[np.arange(n), y] -= 1; G /= n
    else:
        Z = net.logits.copy(); G = np.zeros_like(Z)
        if kind == "margin":
            Zo = Z.copy(); Zo[np.arange(n), y] = -np.inf; j = Zo.argmax(1); G[np.arange(n), j] = 1; G[np.arange(n), y] = -1
        else:
            Zo = Z.copy(); Zo[:, normal] = -np.inf; j = Zo.argmax(1); G[np.arange(n), normal] = 1; G[np.arange(n), j] = -1
    _, _, gX = net.backward(None, y, G); return gX

def fgsm(net, X, y, eps, mask):
    return np.clip(X + eps * np.sign(grad_objective(net, X, y, "ce")) * mask, 0, 1)

def pgd(net, X, y, eps, steps, alpha, restarts, kind, mask, prng, normal=0):
    """L_inf PGD: uniform random start in [-eps, eps] (masked), `steps` signed-gradient steps of size alpha,
    projection onto the eps-ball around X, then clipping to [0, 1], after every step. Fixed number of steps,
    no early stopping. With several restarts a record counts as robust only if every restart fails, and as
    evaded if any restart ends in the normal class. Returns (correct_all, evaded_any)."""
    correct = np.ones(len(y), bool); evaded = np.zeros(len(y), bool)
    for _ in range(restarts):
        Xa = np.clip(X + prng.uniform(-eps, eps, X.shape).astype(np.float32) * mask, 0, 1)
        for _ in range(steps):
            g = grad_objective(net, Xa, y, kind, normal)
            Xa = np.clip(np.clip(Xa + alpha * np.sign(g) * mask, X - eps, X + eps), 0, 1)
        p = net.forward(Xa).argmax(1); correct &= (p == y); evaded |= (p == normal)
    return correct, evaded

def attack_suite(net, X, y, mutable, seed, eps_list=(0.01, 0.05, 0.1), checks=True):
    full = np.ones(X.shape[1], np.float32); prng = np.random.default_rng(1000 + seed); out = {}
    for e in eps_list:
        p = net.forward(fgsm(net, X, y, e, full)).argmax(1); out[f"fgsm_{e}"] = (p == y, p == 0)
        out[f"pgd10_{e}"] = pgd(net, X, y, e, 10, e / 4, 1, "margin", full, prng)
        out[f"pgdN10_{e}"] = pgd(net, X, y, e, 10, e / 4, 1, "normal", full, prng)
    if checks:
        e = 0.05
        out["pgd50_0.05"] = pgd(net, X, y, e, 50, e / 4, 1, "margin", full, prng)
        out["pgd10a2_0.05"] = pgd(net, X, y, e, 10, e / 2, 1, "margin", full, prng)
        out["pgd10r5_0.05"] = pgd(net, X, y, e, 10, e / 4, 5, "margin", full, prng)
        out["pgdnum10_0.05"] = pgd(net, X, y, e, 10, e / 4, 1, "margin", mutable, prng)
        out["pgdNnum10_0.05"] = pgd(net, X, y, e, 10, e / 4, 1, "normal", mutable, prng)
        out["pgdnum10_0.1"] = pgd(net, X, y, 0.1, 10, 0.1 / 4, 1, "margin", mutable, prng)
    return out

def grad_stats(net, X, y, eps=0.05, seed=0):
    """Margin-loss geometry at clean attack records: input-gradient L1 norm, logit margin, their ratio and
    the first-order linearisation error for a random sign perturbation of size eps."""
    net.forward(X); Z = net.logits.copy(); n = len(y); Zo = Z.copy(); Zo[np.arange(n), y] = -np.inf
    m = Z[np.arange(n), y] - Zo.max(1)                       # >0 when correctly classified
    g = grad_objective(net, X, y, "margin"); l1 = np.abs(g).sum(1)
    d = np.random.default_rng(seed).choice([-1.0, 1.0], X.shape).astype(np.float32) * eps
    Xd = np.clip(X + d, 0, 1); d = Xd - X
    net.forward(Xd); Zd = net.logits; Zdo = Zd.copy(); Zdo[np.arange(n), y] = -np.inf; md = Zd[np.arange(n), y] - Zdo.max(1)
    lin = np.abs((-(md) + m) - (g * d).sum(1))               # |L(x+d)-L(x)-g.d| with L = -margin
    return dict(grad_l1_median=float(np.median(l1)), margin_median=float(np.median(m)),
                ratio_median=float(np.median(m / np.maximum(l1, 1e-12))), linerr_median=float(np.median(lin)))

# ---------------------------------------------------------------- one run
def run(cfg, D, act, seed, outdir):
    t_all = time.perf_counter()
    Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]; K = len(D["classes"])
    if cfg.valsplit:
        itr, iva = val_split(ytr); Xv, yv = Xtr[iva], ytr[iva]; Xtr, ytr = Xtr[itr], ytr[itr]
    rng = np.random.default_rng(seed)
    net = MLP([Xtr.shape[1], *cfg.hidden, K], act, rng, cfg.init)
    curve = []; best = (-1, None, 0); bad = 0; t0 = time.perf_counter()
    for ep in range(cfg.epochs):
        perm = rng.permutation(len(ytr)); L = 0
        for i in range(0, len(ytr), cfg.batch):
            j = perm[i:i + cfg.batch]; P = net.forward(Xtr[j]); L += -np.log(P[np.arange(len(j)), ytr[j]] + 1e-12).sum()
            gW, gb, _ = net.backward(P, ytr[j]); net.step(gW, gb, cfg.lr)
        row = dict(epoch=ep + 1, train_loss=float(L / len(ytr)))
        if cfg.valsplit:
            Pv = net.forward(Xv); f1v = float(np.mean(prf(yv, Pv.argmax(1), K)[2]))
            row.update(val_loss=float(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-12, 1)).mean()), val_macro_f1=f1v,
                       val_acc=float((Pv.argmax(1) == yv).mean()))
            if f1v > best[0]: best = (f1v, net.get(), ep + 1); bad = 0
            else:
                bad += 1
                if cfg.patience and bad >= cfg.patience: curve.append(row); break
        curve.append(row)
    ttrain = time.perf_counter() - t0
    if cfg.valsplit and cfg.patience: net.set(best[1])
    res = dict(dataset=cfg.dataset, act=act, seed=seed, init=cfg.init, lr=cfg.lr, epochs_run=len(curve),
               best_epoch=(best[2] if cfg.valsplit else None), hidden=list(cfg.hidden), log=cfg.log, scaling=cfg.scaling,
               valsplit=cfg.valsplit, train_s=ttrain, curve=curve)
    net.forward(D["Xtr"][:20000]); res["dead"] = [float((np.abs(net.df(z)).max(0) < 1e-6).mean()) for z in net.zs]
    P = net.forward(Xte); Z = net.logits.copy(); pred = P.argmax(1)
    Pc, Rc, Fc = prf(yte, pred, K); cm = np.zeros((K, K), int); np.add.at(cm, (yte, pred), 1)
    atk = yte != 0
    res.update(acc=float((pred == yte).mean()), macro_f1=float(np.mean(Fc)), precision=Pc, recall=Rc, f1=Fc, confusion=cm.tolist(),
               det_rate=float((pred[atk] != 0).mean()), fpr=float((pred[~atk] != 0).mean()), calib=calib(P, yte),
               conf_right=float(P.max(1)[pred == yte].mean()), conf_wrong=float(P.max(1)[pred != yte].mean()))
    if cfg.valsplit:
        Pv = net.forward(Xv); Zv = net.logits.copy(); T = fit_temperature(Zv, yv); PT = softmax_T(Z, T)
        res["temperature"] = T; res["calib_T"] = calib(PT, yte)
    un = D["unseen"]
    if un.any():
        kn = atk & ~un; conf = P.max(1)
        res["unseen"] = dict(n_unseen=int(un.sum()), n_known_attack=int(kn.sum()),
            family_acc=float((pred[un] == yte[un]).mean()), pred_normal=float((pred[un] == 0).mean()),
            detected=float((pred[un] != 0).mean()), conf_unseen=float(conf[un].mean()), conf_known=float(conf[kn].mean()),
            family_acc_known=float((pred[kn] == yte[kn]).mean()), pred_normal_known=float((pred[kn] == 0).mean()),
            auroc_msp=auroc(1 - conf[un], 1 - conf[kn]),
            auroc_entropy=auroc(-(P[un] * np.log(P[un] + 1e-12)).sum(1), -(P[kn] * np.log(P[kn] + 1e-12)).sum(1)),
            calib_known=calib(P[kn], yte[kn]), calib_unseen=calib(P[un], yte[un]))
    if cfg.timing:
        res["lat_ms_per_1k"] = latency(net, Xte)
        if act == "GELU":
            res["lat_gelu_tanh_ms_per_1k"] = latency(net, Xte, gelu_tanh)
            Pa = net.forward(Xte, gelu_tanh); res["gelu_tanh_maxabs_prob_diff"] = float(np.abs(Pa - P).max())
            res["gelu_tanh_pred_agree"] = float((Pa.argmax(1) == pred).mean())
    if cfg.attack and cfg.scaling == "minmax":
        Xa, ya = Xte[atk], yte[atk]; cc = pred[atk] == ya
        out = attack_suite(net, Xa, ya, D["mutable"], seed, checks=cfg.checks)
        adv = {}
        for k, (corr, ev) in out.items():
            adv[k] = dict(all_robust_acc=float(corr.mean()), all_evasion=float(ev.mean()),
                          cond_robust_acc=float(corr[cc].mean()), cond_evasion=float(ev[cc].mean()))
        res["adv"] = adv; res["n_attack"] = int(len(ya)); res["n_attack_correct"] = int(cc.sum())
        res["clean_attack_evasion"] = float((pred[atk] == 0).mean())
        res["grad"] = grad_stats(net, Xa[cc], ya[cc], seed=seed)
        os.makedirs(f"{outdir}/rec", exist_ok=True)
        np.savez_compressed(f"{outdir}/rec/{act}_{seed}.npz", clean_correct=np.packbits(cc), clean_normal=np.packbits(pred[atk] == 0),
                            **{f"{k}__c": np.packbits(v[0]) for k, v in out.items()}, **{f"{k}__e": np.packbits(v[1]) for k, v in out.items()})
    if cfg.save_model:
        os.makedirs(f"{outdir}/models", exist_ok=True)
        np.savez(f"{outdir}/models/{act}_{seed}.npz", *net.W, *net.b)
    res["wall_s"] = time.perf_counter() - t_all
    return res


def env_info():
    import scipy
    cpu = "unknown"
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"): cpu = l.split(":", 1)[1].strip(); break
    except Exception: pass
    return dict(cpu=cpu, os=platform.platform(), python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, threads=os.environ.get("OMP_NUM_THREADS"), dtype="float32")


def parse_seeds(s):
    a, b = (s.split("-") + [None])[:2]; return list(range(int(a), int(b) + 1)) if b else [int(x) for x in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nsl"); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--acts", default="all"); ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", default="128,64"); ap.add_argument("--init", default="default")
    ap.add_argument("--no-log", dest="log", action="store_false"); ap.add_argument("--scaling", default="minmax")
    ap.add_argument("--valsplit", action="store_true"); ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--no-attack", dest="attack", action="store_false"); ap.add_argument("--no-checks", dest="checks", action="store_false")
    ap.add_argument("--no-timing", dest="timing", action="store_false"); ap.add_argument("--save-model", action="store_true")
    cfg = ap.parse_args(); cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    acts = list(ACTS) if cfg.acts == "all" else cfg.acts.split(",")
    os.makedirs(cfg.out, exist_ok=True)
    D = load(cfg.dataset, cfg.data, cfg.log, cfg.scaling)
    json.dump(dict(config=vars(cfg) | {"hidden": list(cfg.hidden)}, data=D["info"], env=env_info()), open(f"{cfg.out}/meta.json", "w"), indent=1, default=str)
    print("data", D["info"], flush=True)
    for act in acts:
        for s in parse_seeds(cfg.seeds):
            fn = f"{cfg.out}/{act}_{s}.json"
            if os.path.exists(fn): continue
            r = run(cfg, D, act, s, cfg.out); json.dump(r, open(fn, "w"))
            print(act, s, f"acc={r['acc']:.4f} f1={r['macro_f1']:.4f} t={r['train_s']:.1f}s wall={r['wall_s']:.1f}s", flush=True)
