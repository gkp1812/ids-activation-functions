"""Builds Supplementary_Material.md (converted to .docx with pandoc) from the result files."""
import json, glob, os, numpy as np, pandas as pd
ACTS = ["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "ELU", "GELU", "Swish"]; NAME = {"LeakyReLU": "Leaky ReLU"}
L = lambda a: NAME.get(a, a)


def runs(exp):
    return [json.load(open(f)) for f in sorted(glob.glob(f"runs/{exp}/*_*.json")) if not os.path.basename(f).startswith(("meta", "transfer"))]


def ms(v, s=100, d=1):
    v = np.asarray(v, float) * s; return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def md_table(rows):
    esc = lambda x: str(x).replace("|", "\\|")
    out = ["| " + " | ".join(esc(c) for c in rows[0]) + " |", "|" + "|".join([":---"] * len(rows[0])) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(out)


def per_class(R, classes):
    rows = [["Activation", "Class", "Precision (%)", "Recall (%)", "F1 (%)"]]
    for a in ACTS:
        rr = [r for r in R if r["act"] == a]
        for k, c in enumerate(classes):
            rows.append([L(a), c, ms([r["precision"][k] for r in rr]), ms([r["recall"][k] for r in rr]), ms([r["f1"][k] for r in rr])])
    return md_table(rows)


def confusion(R, classes):
    parts = []
    for a in ACTS:
        cm = np.mean([r["confusion"] for r in R if r["act"] == a], 0)
        rows = [["True \\ predicted"] + classes] + [[classes[i]] + [f"{v:.0f}" for v in cm[i]] for i in range(len(classes))]
        parts.append(f"**{L(a)}**\n\n" + md_table(rows))
    return "\n\n".join(parts)


def adv_all_budgets(R):
    keys = [("fgsm", "FGSM"), ("pgd10", "PGD-10 untargeted"), ("pgdN10", "PGD-10 to normal")]
    rows = [["Activation", "Attack", "\u03b5", "Robust acc., all (%)", "Robust acc., correct-only (%)", "Evasion, all (%)"]]
    for a in ACTS:
        rr = [r for r in R if r["act"] == a]
        for k, kn in keys:
            for e in (0.01, 0.05, 0.1):
                q = [r["adv"][f"{k}_{e}"] for r in rr]
                rows.append([L(a), kn, e, ms([x["all_robust_acc"] for x in q]), ms([x["cond_robust_acc"] for x in q]), ms([x["all_evasion"] for x in q])])
    return md_table(rows)


def pgd_checks(R):
    ks = [("pgd10_0.05", "10 steps, \u03b1 = \u03b5/4"), ("pgd50_0.05", "50 steps"), ("pgd10a2_0.05", "10 steps, \u03b1 = \u03b5/2"), ("pgd10r5_0.05", "10 steps, 5 restarts"),
          ("pgdnum10_0.05", "constrained, \u03b5 = 0.05"), ("pgdnum10_0.1", "constrained, \u03b5 = 0.1"), ("pgdNnum10_0.05", "constrained, to normal, \u03b5 = 0.05")]
    rows = [["Activation"] + [n for _, n in ks]]
    for a in ACTS:
        rr = [r for r in R if r["act"] == a]
        rows.append([L(a)] + [ms([r["adv"][k]["all_evasion" if "N" in k else "all_robust_acc"] for r in rr]) for k, _ in ks])
    return md_table(rows)


def tests_table(tests, names):
    rows = [["Endpoint", "Friedman \u03c7\u00b2 (p)", "Activation", "Mean diff. to ReLU (pp)", "95% bootstrap CI", "Rank-biserial r", "Raw p", "Holm p"]]
    for k, nm in names.items():
        t = tests[k]
        for i, r in enumerate(t["table"]):
            rows.append([nm if i == 0 else "", f"{t['friedman_chi2']:.1f} ({t['friedman_p']:.2g})" if i == 0 else "", r["act"], f"{r['diff']:+.2f}",
                         f"{r['ci_lo']:.2f} to {r['ci_hi']:.2f}", f"{r['r_rb']:.2f}", f"{r['p_raw']:.4f}", f"{r['p_holm']:.4f}"])
    return md_table(rows)


def gradient_table():
    g = pd.read_csv("tables/nsl_gradient_geometry.csv")
    rows = [["Activation", "PGD robust acc. (%)", "Median logit margin", "Median input-gradient L1", "Margin / gradient", "Linearisation error"]]
    for a in ACTS:
        s = g[g.act == a]
        rows.append([L(a), ms(s.pgd), ms(s.margin_median, 1, 1), ms(s.grad_l1_median, 1, 0), ms(s.ratio_median, 1, 4), ms(s.linerr_median, 1, 2)])
    return md_table(rows)


def matrix(path):
    m = pd.read_csv(path, index_col=0)
    return md_table([["Source \\ target"] + list(m.columns)] + [[i] + [f"{v:.1f}" for v in r] for i, r in m.iterrows()])


def main():
    NSL = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    UNSW = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
    Rn, Ru = runs("nsl_main"), runs("unsw_main")
    m = pd.read_csv("tables/S1_attack_mapping.csv")
    s1 = md_table([["Attack type", "Family", "Train records", "Test records", "Held out"]] + m.values.tolist())
    sub = pd.read_csv("tables/nsl_attack_subsets.csv")
    s5 = md_table([list(sub.columns)] + sub.values.tolist())
    tn = json.load(open("tables/nsl_tests.json"))
    tu = json.load(open("tables/numbers_rest_partial.json"))["unsw_tests"]
    tu = {k: dict(friedman_chi2=v["chi2"], friedman_p=v["p"], table=v["table"]) for k, v in tu.items()}
    names_n = {"macro_f1": "Macro-F1 (primary)", "acc": "Accuracy", "ece": "ECE", "pgd10_0.05_all_robust": "PGD robust acc., \u03b5 = 0.05", "pgdN10_0.05_all_evasion": "Evasion, PGD to normal, \u03b5 = 0.05"}
    names_u = {"macro_f1": "Macro-F1 (primary)", "acc": "Accuracy", "ece": "ECE", "pgd": "PGD robust acc., \u03b5 = 0.05", "ev": "Evasion, PGD to normal, \u03b5 = 0.05"}
    lr = pd.read_csv("tables/S7_lr_selection.csv")
    s7 = md_table([["Learning rate", "Activation", "Validation macro-F1 (%)", "Test macro-F1 (%)", "Test SD", "Best epoch", "Epochs run"]] + lr.values.tolist())
    env = json.load(open("runs/nsl_main/transfer_timing_tm.json"))
    E, T = env["env"], env["timing_setup"]
    FIG = "figures/" if os.path.isdir("figures") else ""
    md = f"""# Supplementary Material

Supplement to the revised manuscript \"Artificial Intelligence and Deep Learning in Cybersecurity: A Review of Architectural Paradigms and an Empirical Study of Activation Functions for Intrusion Detection\". All values are mean \u00b1 standard deviation over seeds (10 for NSL-KDD, 5 for UNSW-NB15) unless stated otherwise.

## Table S1. NSL-KDD attack types, families and the held-out subset

The held-out (unseen) subset contains all 3,750 KDDTest+ records whose attack type does not occur in KDDTrain+ (17 types).

{s1}

## Table S2. Per-class results and mean confusion matrices

### NSL-KDD

{per_class(Rn, NSL)}

### UNSW-NB15

{per_class(Ru, UNSW)}

### Mean confusion matrices, NSL-KDD (counts averaged over seeds)

{confusion(Rn, NSL)}

## Table S3. Statistical tests against ReLU

Friedman test with seeds as blocks, exact two-sided Wilcoxon signed-rank tests against ReLU, Holm adjustment within each endpoint family, 95% percentile bootstrap confidence intervals (10,000 resamples) for the paired mean difference, and matched-pairs rank-biserial correlation. Differences are in percentage points.

### NSL-KDD (10 seeds)

{tests_table(tn, names_n)}

### UNSW-NB15 (5 seeds; smallest possible exact Wilcoxon p = 0.0625)

{tests_table(tu, names_u)}

## Table S4. Adversarial results for all attacks and budgets, NSL-KDD

{adv_all_budgets(Rn)}

### PGD strength checks and constrained attack at \u03b5 = 0.05 (robust accuracy over all attack records, evasion for attacks to normal, %)

{pgd_checks(Rn)}

## Table S5. Attack-record subsets per seed, NSL-KDD

Number of attack records classified into the correct family before the attack by each model, and the shared subset correct for all seven models of the seed.

{s5}

## Table S6. Gradient geometry of the trained NSL-KDD models

Medians over the clean, correctly classified attack records of each model, then mean \u00b1 SD over seeds.

{gradient_table()}

## Table S7. Learning-rate selection on the training-only validation split, NSL-KDD

Stratified 10% validation split of KDDTrain+ (seed 12345), up to 50 epochs, early stopping with patience 5 on validation macro-F1. The test set was used only after selection.

{s7}

## Table S8. Transfer attacks (PGD-10, \u03b5 = 0.05): robust accuracy of the target over all attack records (%)

Rows: model used to craft the examples. Columns: model attacked. The diagonal is the white-box attack.

### NSL-KDD

{matrix("tables/S8_transfer_robust_acc.csv")}

### UNSW-NB15

{matrix("tables/S8_transfer_robust_acc_unsw.csv")}

### NSL-KDD, evasion to normal under transferred untargeted attacks (%)

{matrix("tables/S8_transfer_evasion.csv")}

## Timing environment

CPU: {E['cpu']}. Operating system: {E['os']}. Python {E['python']}, NumPy {E['numpy']}, SciPy {E['scipy']}, pandas {E['pandas']}. Precision {T['precision']}, {T['threads']} thread, batch of {T['batch']:,} records, {T['warmup']} warm-up passes, {T['reps']} timed passes, median per model and mean \u00b1 SD over seeds. Pre-processing not included.

## Fig. S2. Reliability diagrams on NSL-KDD

![Reliability diagrams]({FIG}figS2_reliability.png)

Accuracy against mean confidence in 15 equal-width bins, pooled over the 10 seeds (bins with fewer than 20 records not shown). (a) All 22,544 test records. (b) The 3,750 records of the 17 attack types absent from training. The dashed diagonal is perfect calibration.

## Fig. S3. Learning curves on the training-only validation split, NSL-KDD

![Learning curves]({FIG}figS3_learning_curves.png)

Learning rate 10\u207b\u00b3, five seeds, mean over seeds. (a) Validation macro-F1. (b) Training loss (log scale). Each line stops at the last epoch reached by all five seeds. The dotted line marks the 20-epoch budget of the main experiment.
"""
    open("Supplementary_Material.md", "w").write(md)


if __name__ == "__main__":
    main()
