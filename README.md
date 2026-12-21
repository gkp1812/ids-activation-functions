# Activation functions in neural intrusion detection

Code, seed-level results and scripts for the paper
"Artificial Intelligence and Deep Learning in Cybersecurity: A Review of Architectural Paradigms and an Empirical Study of Activation Functions for Intrusion Detection" (Journal of AI, under revision).

The study trains the same fully connected network with seven hidden-layer activation functions
(Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, GELU, Swish) on NSL-KDD and UNSW-NB15. It measures detection
performance, cost, calibration, behaviour on unseen attack subtypes and robustness to white-box and transfer attacks,
with sensitivity analyses for initialisation, learning rate, depth, a Random Forest baseline and a factorial
ablation of inactive ReLU units. Everything is written in NumPy, SciPy and pandas (scikit-learn only for the
Random Forest baseline), so the results do not depend on a deep learning framework.

## Contents

| Path | What it holds |
|---|---|
| `code/ids_exp.py` | Data loading and pre-processing, the MLP, training, all metrics and attacks (one run per activation and seed) |
| `code/grad_check.py` | Finite-difference check of the analytic gradients (result in `gradient_check.json`) |
| `code/rf_baseline.py` | Random Forest baseline on the same features and splits |
| `code/transfer_timing.py` | Transfer attacks between activations and the stand-alone latency benchmark (uses the saved models) |
| `code/analyze_revision.py` | Statistics: Friedman test, exact Wilcoxon tests, Holm adjustment, bootstrap confidence intervals |
| `code/analysis_main.py`, `code/analysis_rest.py` | Tables of the NSL-KDD main experiment, UNSW-NB15, sensitivity analyses, ablation, transfer and timing |
| `code/make_figures.py` | Fig. 3 of the paper and Figs. S2 and S3 of the Supplementary Material |
| `code/build_supplement.py` | Supplementary Material (`Supplementary_Material.md`) |
| `code/build_tables.py` | Runs all of the above analysis scripts in one go |
| `code/run_queue.py`, `runs_queue.txt` | The exact list of commands used for all experiments, run two at a time |
| `runs/<experiment>/<Activation>_<seed>.json` | Seed-level results of every run (metrics, learning curves, calibration, attacks) |
| `runs/<experiment>/rec/*.npz` | Per-record attack outcomes (bit-packed), used for the shared-subset analysis |
| `runs/<experiment>/models/*.npz` | Trained weights of the main NSL-KDD and UNSW-NB15 models |
| `runs/<experiment>/meta.json` | Configuration, dataset summary and software versions of each experiment |
| `runs/*/transfer_timing_tm.json` | Transfer-attack results and latency benchmark |
| `tables/`, `figures/` | Tables and figures of the paper and of the Supplementary Material |

Experiments in `runs/`:

| Folder | Setup |
|---|---|
| `nsl_main` | NSL-KDD, 7 activations x 10 seeds, 20 epochs, learning rate 1e-3 (main results) |
| `unsw_main` | UNSW-NB15, 7 activations x 5 seeds, same setup |
| `nsl_init_he`, `nsl_init_lecun` | Swapped initialisation (He for Sigmoid and Tanh, LeCun for the others), 5 seeds |
| `nsl_val_lr0.0003`, `nsl_val_lr0.001`, `nsl_val_lr0.003` | 10% training-only validation split, up to 50 epochs, early stopping, 5 seeds |
| `nsl_deep` | 256-128-64 hidden units, 5 seeds |
| `abl_<log>_<scaling>_<lr>` | Factorial ablation for ReLU and Leaky ReLU, 5 seeds |
| `rf_nsl`, `rf_unsw` | Random Forest baseline, 200 trees, 5 seeds |

## Data

The datasets are not redistributed here. Download them from their owners and place them as follows:

* NSL-KDD (Canadian Institute for Cybersecurity, University of New Brunswick): `data/nsl/KDDTrain+.txt` and `data/nsl/KDDTest+.txt`
* UNSW-NB15 (UNSW Canberra): the official partition `data/unsw/UNSW_NB15_training-set.csv` (175,341 records) and `data/unsw/UNSW_NB15_testing-set.csv` (82,332 records)

`data/CHECKSUMS.txt` lists the SHA-256 of the files used.

## Reproducing the results

```bash
pip install -r requirements.txt
python code/grad_check.py
python code/run_queue.py            # all experiments of runs_queue.txt, two at a time (about 1.5 hours on 2 CPU cores)
python code/transfer_timing.py --dataset nsl  --data data/nsl  --exp runs/nsl_main  --seeds 0-9 --transfer --timing
python code/transfer_timing.py --dataset unsw --data data/unsw --exp runs/unsw_main --seeds 0-4 --transfer --timing
python code/build_tables.py         # tables/, figures/ and Supplementary_Material.md
```

The analysis step needs only the files in `runs/`, so `python code/build_tables.py` can be run directly on the
released results without the datasets.

A single run, for example:

```bash
python code/ids_exp.py --dataset nsl --data data/nsl --out runs/nsl_main --acts ReLU --seeds 0
```

Seeds 0 to 9 reproduce the NSL-KDD accuracy and macro-F1 of the paper exactly on the same software versions.
Timing values depend on the machine.

## License

MIT License, see `LICENSE`.
