"""Rebuilds the result tables, the numbers used in the text, the Supplementary Material and the figures.

Run from the repository root after all experiments:  python code/build_tables.py
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, "code")
from analysis_main import main_tables  # noqa: E402
import analysis_rest as AR  # noqa: E402
import build_supplement  # noqa: E402
import make_figures  # noqa: E402

os.makedirs("tables", exist_ok=True)

# NSL-KDD main experiment: detection, per-class, calibration, adversarial, subsets, tests, gradient geometry
R, out = main_tables("nsl_main", ["Normal", "DoS", "Probe", "R2L", "U2R"], range(10))
NAMES = {"adv": "adversarial", "grad": "gradient_geometry", "subsets": "attack_subsets", "shared": "shared_subset_seedlevel",
         "confusion": "confusion_mean"}
for k, v in out.items():
    name = "nsl_" + NAMES.get(k, k)
    if isinstance(v, pd.DataFrame):
        v.to_csv(f"tables/{name}.csv", index=False)
    else:
        json.dump(v, open(f"tables/{name}.json", "w"), indent=1, default=float)
# tables/S1_attack_mapping.csv (attack type, family, counts) is shipped with the repository, as it is read from the raw files.

# UNSW-NB15, sensitivity analyses, Random Forest, factorial ablation, transfer attacks and timing
N = {}
AR.unsw(N); AR.sens(N); AR.ablation(N); AR.transfer_timing(N)
json.dump({k: v for k, v in N.items() if k != "unsw_m"}, open("tables/numbers_rest_partial.json", "w"), indent=1, default=float)
for name in ("T6", "T7", "T8"):
    pd.DataFrame(N[name][1:], columns=N[name][0]).to_csv(f"tables/{name}.csv", index=False)

os.makedirs("figures", exist_ok=True)
make_figures.fig3(); make_figures.fig_s2(); make_figures.fig_s3()
build_supplement.main()
print("tables/, figures/ and Supplementary_Material.md written")
