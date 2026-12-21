"""Random Forest baseline on the same features and splits as the MLP study."""
import os, sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ids_exp import load, prf
from sklearn.ensemble import RandomForestClassifier
ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--seeds", default="0,1,2,3,4")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
D = load(a.dataset, a.data); K = len(D["classes"])
Xtr, Xte = D["Xtr"] * 1000.0, D["Xte"] * 1000.0     # rescaled so that no feature value is below 1e-5 in magnitude unless zero
for s in [int(x) for x in a.seeds.split(",")]:
    t = time.perf_counter(); m = RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=1).fit(Xtr, D["ytr"]); tt = time.perf_counter() - t
    p = m.predict(Xte); y = D["yte"]; P, R, F = prf(y, p, K); atk = y != 0
    r = dict(dataset=a.dataset, model="RandomForest", n_estimators=200, seed=s, acc=float((p == y).mean()), macro_f1=float(np.mean(F)),
             precision=P, recall=R, f1=F, det_rate=float((p[atk] != 0).mean()), fpr=float((p[~atk] != 0).mean()), train_s=tt)
    json.dump(r, open(f"{a.out}/RF_{s}.json", "w")); print(s, r["acc"], r["macro_f1"], flush=True)
