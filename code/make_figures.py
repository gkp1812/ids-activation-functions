"""Draws Fig. 3, Fig. S2 and Fig. S3 of the paper from the seed-level results in runs/.

Run from the repository root:  python code/make_figures.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACTS = ["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "ELU", "GELU", "Swish"]
LAB = {"LeakyReLU": "Leaky ReLU"}
COL = {"Sigmoid": "#1f4e79", "Tanh": "#7f7f7f", "ReLU": "#c00000", "LeakyReLU": "#e46c0a", "ELU": "#548235", "GELU": "#7030a0", "Swish": "#000000"}
MK = {"Sigmoid": "o", "Tanh": "s", "ReLU": "D", "LeakyReLU": "^", "ELU": "v", "GELU": "P", "Swish": "X"}
LS = {"Sigmoid": "-", "Tanh": "--", "ReLU": "-", "LeakyReLU": ":", "ELU": "-.", "GELU": (0, (5, 1, 1, 1)), "Swish": (0, (1, 1))}
OUT = "figures"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def runs(exp):
    return [json.load(open(f)) for f in sorted(glob.glob(f"runs/{exp}/*_*.json"))
            if not os.path.basename(f).startswith(("meta", "transfer"))]


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig3():
    R = runs("nsl_main")
    eps = np.array([0, 0.01, 0.05, 0.1])

    def series(a, key, field):
        rr = [r for r in R if r["act"] == a]
        clean = [(r["n_attack_correct"] / r["n_attack"]) if key == "pgd10" else r["clean_attack_evasion"] for r in rr]
        out = [np.array(clean) * 100]
        for e in ("0.01", "0.05", "0.1"):
            out.append(np.array([r["adv"][f"{key}_{e}"][field] for r in rr]) * 100)
        return out

    ck = np.array([[r["unseen"]["conf_known"] for r in R if r["act"] == a] for a in ACTS]) * 100
    cu = np.array([[r["unseen"]["conf_unseen"] for r in R if r["act"] == a] for a in ACTS]) * 100
    pn = np.array([[r["unseen"]["pred_normal"] for r in R if r["act"] == a] for a in ACTS]) * 100
    fig = plt.figure(figsize=(7.2, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3])
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    hs = []
    for a in ACTS:
        for k, (key, field) in enumerate([("pgd10", "all_robust_acc"), ("pgdN10", "all_evasion")]):
            S = series(a, key, field)
            h = ax[k].errorbar(eps + (ACTS.index(a) - 3) * 0.0012, [s.mean() for s in S], yerr=[s.std(ddof=1) for s in S],
                               color=COL[a], marker=MK[a], ms=3.5, lw=1.1, ls=LS[a], capsize=1.5, elinewidth=0.7, label=LAB.get(a, a))
            if k == 0:
                hs.append(h)
    ax[0].set_ylabel("Attack records (%)")
    ax[0].set_title("True family kept (PGD)")
    ax[1].set_title("Evasion (PGD to normal)")
    for x in ax[:2]:
        x.set_xticks([0, 0.05, 0.1]); x.set_ylim(-3, 103); x.set_xlabel(r"Budget $\epsilon$")
    x = np.arange(len(ACTS)); w = 0.38
    ax[2].bar(x - w / 2, ck.mean(1), w, yerr=ck.std(1, ddof=1), color="#9dc3e6", edgecolor="k", lw=0.5, capsize=1.5,
              error_kw=dict(elinewidth=0.7), label="Confidence, known types")
    ax[2].bar(x + w / 2, cu.mean(1), w, yerr=cu.std(1, ddof=1), color="#f4b183", edgecolor="k", lw=0.5, capsize=1.5,
              error_kw=dict(elinewidth=0.7), hatch="///", label="Confidence, unseen types")
    ax[2].errorbar(x + w / 2, pn.mean(1), yerr=pn.std(1, ddof=1), fmt="k^", ms=4, capsize=1.5, elinewidth=0.7, label="Unseen predicted normal")
    ax[2].set_xticks(x); ax[2].set_xticklabels([LAB.get(a, a) for a in ACTS], rotation=40, ha="right", rotation_mode="anchor")
    ax[2].set_ylim(0, 145); ax[2].set_yticks([0, 25, 50, 75, 100])
    ax[2].set_title("Unseen attack subtypes"); ax[2].set_ylabel("Percentage (%)")
    ax[2].legend(loc="upper left", fontsize=7, borderaxespad=0.1, handlelength=1.5)
    fig.legend(hs, [LAB.get(a, a) for a in ACTS], loc="lower center", ncol=7, fontsize=7, bbox_to_anchor=(0.36, -0.01),
               handlelength=2.4, columnspacing=1.0)
    for i, l in enumerate("abc"):
        letter(ax[i], l, dx=-0.2, dy=1.04)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT}/fig3_revised.png"); plt.close(fig)


def pooled_reliability(rr, key):
    acc, conf, n = {}, {}, {}
    for r in rr:
        rel = r[key]["reliability"] if key in r else r["unseen"][key]["reliability"]
        for lo, hi, cnt, a, c in rel:
            k = round(hi, 4); n[k] = n.get(k, 0) + cnt; acc[k] = acc.get(k, 0) + a * cnt; conf[k] = conf.get(k, 0) + c * cnt
    ks = sorted(n)
    return np.array([conf[k] / n[k] for k in ks]), np.array([acc[k] / n[k] for k in ks]), np.array([n[k] for k in ks])


def fig_s2():
    R = runs("nsl_main")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for a in ACTS:
        rr = [r for r in R if r["act"] == a]
        for k, key in enumerate(["calib", "calib_unseen"]):
            c, acc, n = pooled_reliability(rr, key)
            keep = n >= 20
            ax[k].plot(c[keep], acc[keep], color=COL[a], marker=MK[a], ms=3, lw=1.0, ls=LS[a], label=LAB.get(a, a))
    for k, t in enumerate(["All test records", "Unseen attack subtypes"]):
        ax[k].plot([0, 1], [0, 1], color="#6B6B6B", lw=0.8, ls="--")
        ax[k].set_xlim(0.2, 1.02); ax[k].set_ylim(-0.02, 1.02); ax[k].set_xlabel("Mean confidence in bin"); ax[k].set_title(t)
    ax[0].set_ylabel("Accuracy in bin"); ax[0].legend(loc="upper left", fontsize=7)
    for i, l in enumerate("ab"):
        letter(ax[i], l)
    fig.tight_layout(); fig.savefig(f"{OUT}/figS2_reliability.png"); plt.close(fig)


def fig_s3():
    R = runs("nsl_val_lr0.001")
    rows = [dict(act=r["act"], seed=r["seed"], **c) for r in R for c in r["curve"]]
    C = pd.DataFrame(rows)
    C.to_csv("tables/S3_learning_curves_lr1e-3.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a in ACTS:
        s = C[C.act == a]; last = s.groupby("seed").epoch.max().min()
        m = s[s.epoch <= last].groupby("epoch")[["val_macro_f1", "train_loss"]].mean()
        kw = dict(color=COL[a], ls=LS[a], lw=1.1, marker=MK[a], ms=2.5, markevery=5, label=LAB.get(a, a))
        ax[0].plot(m.index, m.val_macro_f1 * 100, **kw); ax[1].plot(m.index, m.train_loss, **kw)
    for k in range(2):
        ax[k].axvline(20, color="#6B6B6B", lw=0.8, ls=":"); ax[k].set_xlabel("Epoch"); ax[k].margins(0.04)
    ax[0].set_ylabel("Validation macro-F1 (%)"); ax[1].set_ylabel("Training loss (cross-entropy)"); ax[1].set_yscale("log")
    ax[0].set_title("Sigmoid converges slowly"); ax[1].set_title("Training loss")
    ax[1].legend(loc="upper right", fontsize=7, ncol=2)
    for i, l in enumerate("ab"):
        letter(ax[i], l)
    fig.tight_layout(); fig.savefig(f"{OUT}/figS3_learning_curves.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig3(); fig_s2(); fig_s3()
    print("figures written to", OUT)
