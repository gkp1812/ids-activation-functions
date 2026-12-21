"""Finite-difference check of the analytic gradients (weights and inputs) for every activation.
Float64, central differences with h = 1e-6, a 6-5-4-5 network and 7 random records.
Pass criterion: relative error |a - n| / max(1e-8, |a| + |n|) below 1e-5 for every checked entry."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ids_exp import MLP, ACTS
rng = np.random.default_rng(0); out = {}
for act in ACTS:
    net = MLP([6, 5, 4, 5], act, rng); net.W = [w.astype(np.float64) for w in net.W]; net.b = [b.astype(np.float64) for b in net.b]
    X = rng.random((7, 6)); y = rng.integers(0, 5, 7)
    L = lambda: -np.log(net.forward(X)[np.arange(7), y]).mean()
    P = net.forward(X); gW, gb, gX = net.backward(P, y); h = 1e-6; errs = []
    for li in range(len(net.W)):
        for (i, j) in [(0, 0), (1, 2), (net.W[li].shape[0] - 1, net.W[li].shape[1] - 1)]:
            net.W[li][i, j] += h; a = L(); net.W[li][i, j] -= 2 * h; b = L(); net.W[li][i, j] += h
            n = (a - b) / (2 * h); errs.append(abs(n - gW[li][i, j]) / max(1e-8, abs(n) + abs(gW[li][i, j])))
    for (i, j) in [(0, 0), (3, 2), (6, 5)]:
        X[i, j] += h; a = L(); X[i, j] -= 2 * h; b = L(); X[i, j] += h
        n = (a - b) / (2 * h); errs.append(abs(n - gX[i, j]) / max(1e-8, abs(n) + abs(gX[i, j])))
    out[act] = dict(max_rel_err=float(max(errs)), n_checked=len(errs), passed=bool(max(errs) < 1e-5))
    print(act, out[act])
json.dump(dict(setup="float64, central difference h=1e-6, tolerance 1e-5 relative", results=out), open("gradient_check.json", "w"), indent=1)
