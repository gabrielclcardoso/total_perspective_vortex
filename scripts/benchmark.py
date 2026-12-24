"""Empirical benchmark over (frequency band, channel set, CSP n_components)."""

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

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

from tpv.config import (
    ACTIVE_RUNS,
    CHANNEL_SETS,
    DEV_SUBJECTS,
    EDGE_CASE_128HZ_SUBJECTS,
    EXPERIMENTS,
    FREQ_BANDS,
    N_COMPONENTS_GRID,
    N_SUBJECTS,
    RESULTS_DIR,
)
from tpv.download import parse_range
from tpv.pipeline import create_pipeline
from tpv.preprocessing import (
    assemble_experiment_data,
    extract_epochs,
    filter_raw,
    get_epoch_data_and_labels,
    load_raw,
    resolve_channel_indices,
)

SUBJECT_PRESETS = {
    "dev": list(DEV_SUBJECTS),
    "edge": list(EDGE_CASE_128HZ_SUBJECTS),
    "all": list(range(1, N_SUBJECTS + 1)),
}


def evaluate_subject(subject: int) -> dict[tuple[str, str, int], list[float]]:
    raw_runs = {run: load_raw(subject, run) for run in ACTIVE_RUNS}
    ch_names = list(raw_runs[ACTIVE_RUNS[0]].ch_names)
    ch_indices = {cs: resolve_channel_indices(ch_names, cs) for cs in CHANNEL_SETS}
    exp_ids = sorted(EXPERIMENTS)
    logo = LeaveOneGroupOut()

    scores = {}
    for band, (lo, hi) in FREQ_BANDS.items():
        run_data = {
            run: get_epoch_data_and_labels(
                extract_epochs(filter_raw(raw, l_freq=lo, h_freq=hi))
            )
            for run, raw in raw_runs.items()
        }
        exp_data = {eid: assemble_experiment_data(run_data, eid) for eid in exp_ids}

        for cs, idx in ch_indices.items():
            for k in N_COMPONENTS_GRID:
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
                        f"Non-finite score on S{subject:03d} exp {eid}"
                    )
                    exp_scores.append(float(folds.mean()))
                scores[(band, cs, k)] = exp_scores
        print(".", end="", file=sys.stderr, flush=True)

    return scores


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else "dev"
    subjects = SUBJECT_PRESETS[arg] if arg in SUBJECT_PRESETS else parse_range(arg)

    print(
        f"Running {len(subjects)} subject(s) ({len(subjects) * len(FREQ_BANDS)} bands) ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=min(os.cpu_count() or 1, len(subjects))
    ) as pool:
        results = list(pool.map(evaluate_subject, subjects))
    print(" done", file=sys.stderr, flush=True)

    configs = [
        (b, cs, k) for b in FREQ_BANDS for cs in CHANNEL_SETS for k in N_COMPONENTS_GRID
    ]
    rows = []
    for cfg in configs:
        mat = np.array([res[cfg] for res in results])
        subj_means = mat.mean(axis=1)
        std = float(subj_means.std(ddof=1)) if len(subjects) > 1 else 0.0
        rows.append((cfg, mat.mean(axis=0), float(subj_means.mean()), std))
    rows.sort(key=lambda r: r[2], reverse=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"benchmark_{arg.replace(',', '_')}.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "band",
                "channels",
                "n_components",
                *(f"exp_{i}" for i in range(len(EXPERIMENTS))),
                "mean",
                "std",
            ]
        )
        for (band, cs, k), exp_means, mean, std in rows:
            writer.writerow(
                [
                    band,
                    cs,
                    k,
                    *(f"{v:.4f}" for v in exp_means),
                    f"{mean:.4f}",
                    f"{std:.4f}",
                ]
            )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
