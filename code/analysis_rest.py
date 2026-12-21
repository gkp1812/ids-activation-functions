"""UNSW-NB15, sensitivity, ablation, RF, transfer and timing summaries -> numbers_rest.json."""
import json, glob, os, sys, numpy as np, pandas as pd
sys.path.insert(0, "code")
from analyze_revision import load, get, compare_to_ref, ACTS, NAME
L = lambda a: NAME.get(a, a)
f1 = lambda v, d=1: f"{v:.{d}f}"


def msv(v, s=100, d=1):
    v = np.asarray(v, float) * s; return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def mean(R, a, fn): return get(R, a, fn).mean() * 100


def unsw(N):
    R = load("unsw_main"); classes = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Recon.", "Analysis", "Backdoor", "Shellcode", "Worms"]
    adv = lambda k, f: (lambda r: r["adv"][k][f])
    T7 = [["Activation", "Accuracy", "Macro-F1", "Detection rate", "FPR", "ECE", "PGD robust acc.", "Evasion, PGD to normal"]]
    for a in ACTS:
        T7.append([L(a), msv(get(R, a, lambda r: r["acc"])), msv(get(R, a, lambda r: r["macro_f1"])), msv(get(R, a, lambda r: r["det_rate"])),
                   msv(get(R, a, lambda r: r["fpr"])), msv(get(R, a, lambda r: r["calib"]["ece"])),
                   msv(get(R, a, adv("pgd10_0.05", "all_robust_acc"))), msv(get(R, a, adv("pgdN10_0.05", "all_evasion")))])
    N["T7"] = T7
    tests = {k: compare_to_ref(R, fn) for k, fn in {"macro_f1": lambda r: r["macro_f1"], "acc": lambda r: r["acc"],
                                                    "pgd": adv("pgd10_0.05", "all_robust_acc"), "ev": adv("pgdN10_0.05", "all_evasion"),
                                                    "ece": lambda r: r["calib"]["ece"]}.items()}
    N["unsw_tests"] = {k: dict(chi2=v["friedman_chi2"], p=v["friedman_p"], table=v["table"].round(4).to_dict("records")) for k, v in tests.items()}
    N["unsw_n_attack"] = f"{R[0]['n_attack']:,}"
    N["unsw_train_counts"] = "56,000 / 40,000 / 33,393 / 18,184 / 12,264 / 10,491 / 2,000 / 1,746 / 1,133 / 130"
    N["unsw_test_counts"] = "37,000 / 18,871 / 11,132 / 6,062 / 4,089 / 3,496 / 677 / 583 / 378 / 44"
    N["unsw_nfeat"] = json.load(open("runs/unsw_main/meta.json"))["data"]["n_features"]
    m = {k: {a: mean(R, a, fn) for a in ACTS} for k, fn in {"f1": lambda r: r["macro_f1"], "acc": lambda r: r["acc"], "pgd": adv("pgd10_0.05", "all_robust_acc"),
                                                          "ev": adv("pgdN10_0.05", "all_evasion"), "evu": adv("pgd10_0.05", "all_evasion"),
                                                          "clean_ev": lambda r: r["clean_attack_evasion"], "ece": lambda r: r["calib"]["ece"]}.items()}
    N["unsw_m"] = m
    pc = pd.DataFrame([dict(act=L(a), cls=c, f1=np.mean([r["f1"][k] for r in R if r["act"] == a]) * 100) for a in ACTS for k, c in enumerate(classes)])
    N["unsw_pc"] = pc.pivot(index="act", columns="cls", values="f1").round(1).to_dict()
    return R


def sens(N):
    out = {}
    base = load("nsl_main")
    def summ(R, a, seeds=range(5)):
        rr = [r for r in R if r["act"] == a and r["seed"] in seeds]
        if not rr: return None
        d = dict(f1=[r["macro_f1"] for r in rr], acc=[r["acc"] for r in rr])
        if "adv" in rr[0]: d["pgd"] = [r["adv"]["pgd10_0.05"]["all_robust_acc"] for r in rr]
        if "calib_T" in rr[0]: d["ece"] = [r["calib"]["ece"] for r in rr]; d["eceT"] = [r["calib_T"]["ece"] for r in rr]; d["T"] = [r["temperature"] for r in rr]
        d["epochs"] = [r["epochs_run"] for r in rr]; d["best_epoch"] = [r["best_epoch"] for r in rr]
        return d
    init = load("nsl_init_he") + load("nsl_init_lecun"); deep = load("nsl_deep")
    lrs = {lr: load(f"nsl_val_lr{lr}") for lr in ("0.0003", "0.001", "0.003")}
    # select LR per activation by mean validation macro-F1 at the best epoch
    sel = {}
    for a in ACTS:
        best = None
        for lr, R in lrs.items():
            rr = [r for r in R if r["act"] == a]
            if not rr: continue
            v = np.mean([max(c["val_macro_f1"] for c in r["curve"]) for r in rr])
            if best is None or v > best[1]: best = (lr, v)
        sel[a] = best[0]
    T8 = [["Activation", "Macro-F1, default", "Macro-F1, swapped init.", "Macro-F1, selected LR", "Selected LR (epochs)", "Macro-F1, deeper net", "PGD, default", "PGD, swapped init.", "PGD, deeper net"]]
    rows = {}
    for a in ACTS:
        b = summ(base, a); i = summ(init, a); s = summ(lrs[sel[a]], a); dp = summ(deep, a)
        ep = np.mean(s["best_epoch"]) if s and s["best_epoch"][0] is not None else float("nan")
        T8.append([L(a), msv(b["f1"]), msv(i["f1"]) if i else "\u2013", msv(s["f1"]), f"{float(sel[a]):g} ({ep:.0f})", msv(dp["f1"]) if dp else "\u2013",
                   msv(b["pgd"]), msv(i["pgd"]) if i and "pgd" in i else "\u2013", msv(dp["pgd"]) if dp and "pgd" in dp else "\u2013"])
        rows[a] = dict(base_f1=np.mean(b["f1"]) * 100, init_f1=np.mean(i["f1"]) * 100 if i else None, sel_f1=np.mean(s["f1"]) * 100, deep_f1=np.mean(dp["f1"]) * 100 if dp else None,
                       base_pgd=np.mean(b["pgd"]) * 100, init_pgd=np.mean(i["pgd"]) * 100 if i and "pgd" in i else None, deep_pgd=np.mean(dp["pgd"]) * 100 if dp and "pgd" in dp else None,
                       sel_lr=sel[a], sel_ep=ep, ece=np.mean(s["ece"]) * 100, eceT=np.mean(s["eceT"]) * 100, T=np.mean(s["T"]))
    N["T8"] = T8; N["sens_rows"] = rows
    # per-LR table for the supplement
    sup = []
    for lr, R in lrs.items():
        for a in ACTS:
            rr = [r for r in R if r["act"] == a]
            sup.append(dict(lr=lr, act=L(a), val_f1=np.mean([max(c["val_macro_f1"] for c in r["curve"]) for r in rr]) * 100,
                            test_f1=np.mean([r["macro_f1"] for r in rr]) * 100, test_f1_sd=np.std([r["macro_f1"] for r in rr], ddof=1) * 100,
                            best_epoch=np.mean([r["best_epoch"] for r in rr]), epochs_run=np.mean([r["epochs_run"] for r in rr])))
    pd.DataFrame(sup).round(2).to_csv("tables/S7_lr_selection.csv", index=False)
    N["ts_before"] = f1(np.mean([rows[a]["ece"] for a in ACTS])); N["ts_after"] = f1(np.mean([rows[a]["eceT"] for a in ACTS]))
    # RF
    for ds in ("nsl", "unsw"):
        rf = [json.load(open(f)) for f in glob.glob(f"runs/rf_{ds}/RF_*.json")]
        N[f"rf_{ds}_f1"] = f1(np.mean([r["macro_f1"] for r in rf]) * 100); N[f"rf_{ds}_acc"] = f1(np.mean([r["acc"] for r in rf]) * 100)
        N[f"rf_{ds}_f1_full"] = msv([r["macro_f1"] for r in rf]) + "%"
    return rows


def ablation(N):
    T6 = [["Log transform", "Scaling", "Learning rate", "Activation", "Inactive L1 (%)", "Inactive L2 (%)", "Accuracy (%)", "Macro-F1 (%)"]]
    res = {}
    for log in ("log", "nolog"):
        for sc in ("minmax", "zscore"):
            for lr in ("0.001", "0.01"):
                R = load(f"abl_{log}_{sc}_{lr}")
                for a in ("ReLU", "LeakyReLU"):
                    rr = [r for r in R if r["act"] == a]
                    d = np.array([r["dead"] for r in rr]) * 100
                    T6.append(["yes" if log == "log" else "no", "min\u2013max" if sc == "minmax" else "z-score", "$10^{-3}$" if lr == "0.001" else "$10^{-2}$", L(a),
                               f"{d[:, 0].mean():.1f} ± {d[:, 0].std(ddof=1):.1f}", f"{d[:, 1].mean():.1f} ± {d[:, 1].std(ddof=1):.1f}",
                               msv([r["acc"] for r in rr]), msv([r["macro_f1"] for r in rr])])
                    res[(log, sc, lr, a)] = dict(d1=d[:, 0].mean(), d2=d[:, 1].mean(), f1=np.mean([r["macro_f1"] for r in rr]) * 100, acc=np.mean([r["acc"] for r in rr]) * 100)
    N["T6"] = T6
    N["abl"] = {"|".join(k): v for k, v in res.items()}
    return res


def transfer_timing(N):
    t = json.load(open("runs/nsl_main/transfer_timing_tm.json"))["transfer_pgd10_eps0.05"]
    M = pd.DataFrame({src: {tgt: np.mean([x["all_robust_acc"] for x in t[f"{src}->{tgt}"]]) * 100 for tgt in ACTS} for src in ACTS}).T  # rows = source
    E = pd.DataFrame({src: {tgt: np.mean([x["all_evasion"] for x in t[f"{src}->{tgt}"]]) * 100 for tgt in ACTS} for src in ACTS}).T
    M.rename(index=L, columns=L).round(1).to_csv("tables/S8_transfer_robust_acc.csv"); E.rename(index=L, columns=L).round(1).to_csv("tables/S8_transfer_evasion.csv")
    tu = json.load(open("runs/unsw_main/transfer_timing_tm.json"))["transfer_pgd10_eps0.05"]
    MU = pd.DataFrame({s: {g: np.mean([x["all_robust_acc"] for x in tu[f"{s}->{g}"]]) * 100 for g in ACTS} for s in ACTS}).T
    MU.rename(index=L, columns=L).round(1).to_csv("tables/S8_transfer_robust_acc_unsw.csv")
    N["transfer_M"] = M.round(2).to_dict(); N["transfer_E"] = E.round(2).to_dict()
    tm = json.load(open("runs/nsl_main/transfer_timing_tm.json"))
    lat = tm["latency_ms_per_1k"]
    for a in ACTS:
        v = np.array(lat[a]); N["lat_" + L(a)] = f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
    g = np.array(lat["GELU_tanh_approx"]); N["lat_gelu_tanh"] = f"{g.mean():.2f}"; N["lat_gelu_exact"] = f"{np.mean(lat['GELU']):.2f}"
    N["lat_ReLU_m"] = np.mean(lat["ReLU"]); N["lat_means"] = {L(a): float(np.mean(lat[a])) for a in ACTS}
    env = tm["env"]; N.update(env_cpu=env["cpu"], env_os=env["os"], env_py=env["python"], env_np=env["numpy"], env_sp=env["scipy"], env_pd=env["pandas"])
    return M, E
