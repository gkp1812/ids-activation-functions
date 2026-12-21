"""Transfer attacks between activation functions, and a stand-alone latency benchmark of saved models.
Run after the main experiments (needs runs/<exp>/models)."""
import os, sys, json, time, glob, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ids_exp import load, MLP, ACTS, pgd, latency, gelu_tanh, env_info
ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--data"); ap.add_argument("--exp"); ap.add_argument("--seeds", default="0-9")
ap.add_argument("--transfer", action="store_true"); ap.add_argument("--timing", action="store_true")
a = ap.parse_args(); lo, hi = map(int, a.seeds.split("-")); seeds = range(lo, hi + 1)
D = load(a.dataset, a.data); K = len(D["classes"]); acts = list(ACTS)
def model(act, s):
    z = np.load(f"{a.exp}/models/{act}_{s}.npz"); arr = [z[f"arr_{i}"] for i in range(len(z.files))]; n = len(arr) // 2
    net = MLP([D["Xtr"].shape[1], *[w.shape[1] for w in arr[:n - 1]], K], act, np.random.default_rng(0)); net.W, net.b = arr[:n], arr[n:]; return net
out = {"env": env_info()}
if a.timing:
    T = {}
    for act in acts:
        for s in seeds:
            net = model(act, s); T.setdefault(act, []).append(latency(net, D["Xte"]))
            if act == "GELU": T.setdefault("GELU_tanh_approx", []).append(latency(net, D["Xte"], gelu_tanh))
        print("timing", act, np.mean(T[act]), flush=True)
    out["latency_ms_per_1k"] = T
    out["timing_setup"] = dict(batch=int(len(D["Xte"])), warmup=3, reps=15, statistic="median of reps per model; mean and SD over seeds",
                               precision="float32", threads=1, preprocessing_included=False, run_alone=True)
if a.transfer:
    atk = D["yte"] != 0; X, y = D["Xte"][atk], D["yte"][atk]; M = {}
    for s in seeds:
        nets = {act: model(act, s) for act in acts}
        for src in acts:
            prng = np.random.default_rng(5000 + s); e = 0.05; full = np.ones(X.shape[1], np.float32)
            # craft on the source model: same PGD as the white-box attack, but keep the adversarial inputs
            Xa = np.clip(X + prng.uniform(-e, e, X.shape).astype(np.float32), 0, 1)
            from ids_exp import grad_objective
            for _ in range(10):
                g = grad_objective(nets[src], Xa, y, "margin"); Xa = np.clip(np.clip(Xa + e / 4 * np.sign(g), X - e, X + e), 0, 1)
            for tgt in acts:
                p = nets[tgt].forward(Xa).argmax(1); p0 = nets[tgt].forward(X).argmax(1); cc = p0 == y
                M.setdefault(f"{src}->{tgt}", []).append(dict(all_robust_acc=float((p == y).mean()), cond_robust_acc=float((p[cc] == y[cc]).mean()),
                                                         all_evasion=float((p == 0).mean())))
        print("transfer seed", s, flush=True)
    out["transfer_pgd10_eps0.05"] = M
json.dump(out, open(f"{a.exp}/transfer_timing_{'t' if a.transfer else ''}{'m' if a.timing else ''}.json", "w"))
