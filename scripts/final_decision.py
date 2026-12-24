"""Paired per-subject comparison of the top two benchmark finalists on dev subjects."""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(var, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import cast

import numpy as np
from scipy.stats import ttest_rel, wilcoxon
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

from tpv.config import (
    ACTIVE_RUNS,
    DEV_SUBJECTS,
    EXPERIMENTS,
    FREQ_BANDS,
    RESULTS_DIR,
)
from tpv.pipeline import create_pipeline
from tpv.preprocessing import (
    assemble_experiment_data,
    extract_epochs,
    filter_raw,
    get_epoch_data_and_labels,
    load_raw,
    resolve_channel_indices,
)

CANDIDATE_A = ("8-30", "all_64", 8)
LABEL_A = "all_64_k8"

CANDIDATE_B = ("8-30", "motor_core_9", 6)
LABEL_B = "motor_core_9_k6"

TIE_TOL = 1e-12


def evaluate_subject(subject: int) -> tuple[int, list[float], list[float]]:
    raw_runs = {run: load_raw(subject, run) for run in ACTIVE_RUNS}
    ch_names = list(raw_runs[ACTIVE_RUNS[0]].ch_names)
    candidates = (CANDIDATE_A, CANDIDATE_B)

    unique_channels = {cs for _, cs, _ in candidates}
    ch_indices = {cs: resolve_channel_indices(ch_names, cs) for cs in unique_channels}

    unique_bands = sorted({band for band, _, _ in candidates})
    exp_ids = sorted(EXPERIMENTS)
    band_exp_data = {}
    for band in unique_bands:
        lo, hi = FREQ_BANDS[band]
        run_data = {
            run: get_epoch_data_and_labels(
                extract_epochs(filter_raw(raw, l_freq=lo, h_freq=hi))
            )
            for run, raw in raw_runs.items()
        }
        band_exp_data[band] = {
            eid: assemble_experiment_data(run_data, eid) for eid in exp_ids
        }

    logo = LeaveOneGroupOut()
    cand_scores: list[list[float]] = []
    for band, cs, k in candidates:
        idx = ch_indices[cs]
        exp_data = band_exp_data[band]
        exp_scores = []
        for eid in exp_ids:
            X, y, groups = exp_data[eid]
            folds = cross_val_score(
                create_pipeline(n_components=k),
                X[:, idx, :],
                y,
                groups=groups,
                cv=logo,
                error_score="raise",  # type: ignore[arg-type]
            )
            assert np.isfinite(folds).all(), (
                f"Non-finite score on S{subject:03d} ({band}/{cs}/k={k}) exp {eid}"
            )
            exp_scores.append(float(folds.mean()))
        cand_scores.append(exp_scores)

    print(".", end="", file=sys.stderr, flush=True)
    return subject, cand_scores[0], cand_scores[1]


def _winner_label(diff: float) -> str:
    if diff > TIE_TOL:
        return LABEL_A
    if diff < -TIE_TOL:
        return LABEL_B
    return "tie"


def _print_summary(
    subjects: list[int],
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    out_path: os.PathLike[str],
) -> None:
    means_a = mat_a.mean(axis=1)
    means_b = mat_b.mean(axis=1)
    diffs = means_a - means_b
    n = len(subjects)
    subj_tags = [f"S{s:03d}" for s in subjects]

    print(f"Finalist Comparison on {n} Dev Subjects (LeaveOneGroupOut)")
    print(
        f"  A ({LABEL_A}): band={CANDIDATE_A[0]}, channels={CANDIDATE_A[1]}, k={CANDIDATE_A[2]}"
    )
    print(
        f"  B ({LABEL_B}): band={CANDIDATE_B[0]}, channels={CANDIDATE_B[1]}, k={CANDIDATE_B[2]}"
    )
    print()

    print("Marginal Stats (6-experiment mean per subject):")
    print(
        f"  {'Candidate':<16} {'Mean':>7} {'Std':>7} {'Median':>7} "
        f"{'Min (Subj)':>14} {'Max (Subj)':>14} {'>=0.60':>8}"
    )
    for label, vals in ((LABEL_A, means_a), (LABEL_B, means_b)):
        min_i = int(np.argmin(vals))
        max_i = int(np.argmax(vals))
        n_pass = int(np.sum(vals >= 0.60))
        std_val = float(vals.std(ddof=1)) if n > 1 else 0.0
        print(
            f"  {label:<16} {vals.mean():>7.4f} {std_val:>7.4f} {np.median(vals):>7.4f} "
            f"{vals[min_i]:>6.4f} ({subj_tags[min_i]}) {vals[max_i]:>6.4f} ({subj_tags[max_i]}) "
            f"{n_pass:>4}/{n:<3}"
        )
    print()

    wins_a = int(np.sum(diffs > TIE_TOL))
    wins_b = int(np.sum(diffs < -TIE_TOL))
    ties = n - wins_a - wins_b
    diff_std = float(diffs.std(ddof=1)) if n > 1 else 0.0
    diff_sem = diff_std / np.sqrt(n) if n > 0 else 0.0
    min_di = int(np.argmin(diffs))
    max_di = int(np.argmax(diffs))

    print(f"Paired Differences ({LABEL_A} - {LABEL_B}):")
    print(f"  Mean diff   : {diffs.mean():+.4f}")
    print(f"  Median diff : {np.median(diffs):+.4f}")
    print(f"  Std (ddof=1): {diff_std:.4f}")
    print(f"  Paired SEM  : {diff_sem:.4f}")
    print(f"  Min diff    : {diffs[min_di]:+.4f} ({subj_tags[min_di]})")
    print(f"  Max diff    : {diffs[max_di]:+.4f} ({subj_tags[max_di]})")
    print(f"  Win/Loss/Tie: {wins_a} {LABEL_A} / {wins_b} {LABEL_B} / {ties} tie")

    if n > 1 and not np.allclose(diffs, 0.0, atol=TIE_TOL):
        t_res = ttest_rel(means_a, means_b)
        w_stat, w_pval = cast(
            tuple[float, float], wilcoxon(diffs, zero_method="wilcox")
        )
        print(
            f"  Paired t-test   : t = {float(t_res.statistic):+.4f}, p = {float(t_res.pvalue):.4f}"
        )
        print(
            f"  Wilcoxon signed : stat = {float(w_stat):.1f}, p = {float(w_pval):.4f}"
        )
    else:
        print("  Paired t-test   : N/A (all differences are zero)")
        print("  Wilcoxon signed : N/A (all differences are zero)")
    print()

    print("Per-Experiment Mean Comparison:")
    print(f"  {'Exp':<6} {LABEL_A:>12} {LABEL_B:>16} {'Diff (A-B)':>12} {'A Wins':>10}")
    for i in range(mat_a.shape[1]):
        exp_diff = mat_a[:, i] - mat_b[:, i]
        exp_wins_a = int(np.sum(exp_diff > TIE_TOL))
        print(
            f"  exp_{i:<2} {mat_a[:, i].mean():>12.4f} {mat_b[:, i].mean():>16.4f} "
            f"{exp_diff.mean():>+12.4f} {exp_wins_a:>5}/{n:<4}"
        )
    print()
    print(f"Saved {out_path}")


def main() -> None:
    subjects = list(DEV_SUBJECTS)
    print(
        f"Evaluating {LABEL_A} vs {LABEL_B} on {len(subjects)} dev subject(s) ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=min(os.cpu_count() or 1, len(subjects))
    ) as pool:
        results = list(pool.map(evaluate_subject, subjects))
    print(" done", file=sys.stderr, flush=True)

    results.sort(key=lambda r: r[0])
    sorted_subjects = [r[0] for r in results]
    mat_a = np.array([r[1] for r in results], dtype=float)
    mat_b = np.array([r[2] for r in results], dtype=float)
    n_exp = mat_a.shape[1]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "final_decision_dev.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "subject",
                f"{LABEL_A}_mean",
                f"{LABEL_B}_mean",
                "diff",
                "winner",
                *(f"{LABEL_A}_exp_{i}" for i in range(n_exp)),
                *(f"{LABEL_B}_exp_{i}" for i in range(n_exp)),
            ]
        )
        for i, subject in enumerate(sorted_subjects):
            a_mean = float(mat_a[i].mean())
            b_mean = float(mat_b[i].mean())
            diff = a_mean - b_mean
            writer.writerow(
                [
                    f"S{subject:03d}",
                    f"{a_mean:.4f}",
                    f"{b_mean:.4f}",
                    f"{diff:+.4f}",
                    _winner_label(diff),
                    *(f"{v:.4f}" for v in mat_a[i]),
                    *(f"{v:.4f}" for v in mat_b[i]),
                ]
            )

    _print_summary(sorted_subjects, mat_a, mat_b, out_path)


if __name__ == "__main__":
    main()
