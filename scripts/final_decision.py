"""Paired per-subject comparison of the top two benchmark finalists on dev subjects."""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
for _p in (ROOT_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from benchmark import DEV_SUBJECTS, FREQ_BANDS, RESULTS_DIR, resolve_channel_indices
from scipy.stats import ttest_rel, wilcoxon
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

from csp import make_pipeline
from preprocessing import (
    ACTIVE_RUNS,
    EXPERIMENTS,
    assemble_experiment_data,
    extract_epochs,
    filter_raw,
    load_raw,
)

CANDIDATES = (("all_64_k8", "8-30", "all_64", 8), ("motor_core_9_k6", "8-30", "motor_core_9", 6))
TIE_TOL = 1e-12


def evaluate_subject(subject: int) -> tuple[int, list[float], list[float]]:
    raw_runs = {run: load_raw(subject, run) for run in ACTIVE_RUNS}
    ch_names = list(raw_runs[ACTIVE_RUNS[0]].ch_names)
    exp_ids = sorted(EXPERIMENTS)

    band_exp_data = {}
    for band in {b for _, b, _, _ in CANDIDATES}:
        lo, hi = FREQ_BANDS[band]
        run_data = {
            run: extract_epochs(filter_raw(raw, l_freq=lo, h_freq=hi))
            for run, raw in raw_runs.items()
        }
        band_exp_data[band] = {
            eid: assemble_experiment_data(run_data, eid) for eid in exp_ids
        }

    logo = LeaveOneGroupOut()
    cand_scores: list[list[float]] = []
    for _, band, cs, k in CANDIDATES:
        idx = resolve_channel_indices(ch_names, cs)
        exp_scores = []
        for eid in exp_ids:
            X, y, groups = band_exp_data[band][eid]
            folds = cross_val_score(
                make_pipeline(n_components=k),
                X[:, idx, :],
                y,
                groups=groups,
                cv=logo,
                error_score="raise",
            )
            if not np.isfinite(folds).all():
                raise RuntimeError(f"Non-finite score on S{subject:03d} ({band}/{cs}/k={k}) exp {eid}")
            exp_scores.append(float(folds.mean()))
        cand_scores.append(exp_scores)

    print(".", end="", file=sys.stderr, flush=True)
    return subject, cand_scores[0], cand_scores[1]


def main() -> None:
    subjects = list(DEV_SUBJECTS)
    label_a, label_b = CANDIDATES[0][0], CANDIDATES[1][0]
    print(f"Evaluating {label_a} vs {label_b} on {len(subjects)} dev subjects ", end="", file=sys.stderr, flush=True)

    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, len(subjects))) as pool:
        results = sorted(pool.map(evaluate_subject, subjects), key=lambda r: r[0])
    print(" done", file=sys.stderr, flush=True)

    sorted_subjects = [r[0] for r in results]
    mat_a = np.array([r[1] for r in results], dtype=float)
    mat_b = np.array([r[2] for r in results], dtype=float)
    means_a, means_b = mat_a.mean(axis=1), mat_b.mean(axis=1)
    diffs = means_a - means_b

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "final_decision_dev.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "subject", f"{label_a}_mean", f"{label_b}_mean", "diff", "winner",
            *(f"{label_a}_exp_{i}" for i in range(mat_a.shape[1])),
            *(f"{label_b}_exp_{i}" for i in range(mat_b.shape[1])),
        ])
        for i, subj in enumerate(sorted_subjects):
            winner = label_a if diffs[i] > TIE_TOL else label_b if diffs[i] < -TIE_TOL else "tie"
            writer.writerow([
                f"S{subj:03d}", f"{means_a[i]:.4f}", f"{means_b[i]:.4f}", f"{diffs[i]:+.4f}", winner,
                *(f"{v:.4f}" for v in mat_a[i]), *(f"{v:.4f}" for v in mat_b[i]),
            ])

    t_res = ttest_rel(means_a, means_b)
    w_stat, w_pval = wilcoxon(diffs, zero_method="wilcox")
    print(f"{label_a}: mean={means_a.mean():.4f} std={means_a.std(ddof=1):.4f} (>=0.60: {(means_a >= 0.60).sum()}/{len(subjects)})")
    print(f"{label_b}: mean={means_b.mean():.4f} std={means_b.std(ddof=1):.4f} (>=0.60: {(means_b >= 0.60).sum()}/{len(subjects)})")
    print(
        f"Paired diff ({label_a} - {label_b}): mean={diffs.mean():+.4f}, "
        f"wins={(diffs > TIE_TOL).sum()}/{(diffs < -TIE_TOL).sum()}, "
        f"t={float(t_res.statistic):+.4f} (p={float(t_res.pvalue):.4f}), "
        f"wilcoxon={float(w_stat):.1f} (p={float(w_pval):.4f})"
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
