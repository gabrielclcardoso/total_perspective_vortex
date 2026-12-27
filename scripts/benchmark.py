"""Empirical grid benchmark over (frequency band, channel set, CSP n_components)."""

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

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import csv
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

from csp import make_pipeline
from preprocessing import (
    ACTIVE_RUNS,
    EXPERIMENTS,
    N_SUBJECTS,
    assemble_experiment_data,
    extract_epochs,
    filter_raw,
    load_raw,
)

RESULTS_DIR = ROOT_DIR / "results"
DEV_SUBJECTS: tuple[int, ...] = tuple(range(1, N_SUBJECTS + 1, 5))
EDGE_CASE_128HZ_SUBJECTS: tuple[int, ...] = (88, 92, 100)

FREQ_BANDS: dict[str, tuple[float, float]] = {
    "8-13": (8.0, 13.0),
    "13-30": (13.0, 30.0),
    "8-30": (8.0, 30.0),
    "4-30": (4.0, 30.0),
    "8-40": (8.0, 40.0),
}
N_COMPONENTS_GRID: tuple[int, ...] = (2, 4, 6, 8)
CHANNEL_SETS: dict[str, tuple[str, ...] | None] = {
    "all_64": None,
    "motor_21": (
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    ),
    "motor_core_9": ("FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"),
}
SUBJECT_PRESETS = {
    "dev": list(DEV_SUBJECTS),
    "edge": list(EDGE_CASE_128HZ_SUBJECTS),
    "all": list(range(1, N_SUBJECTS + 1)),
}


def resolve_channel_indices(ch_names: Sequence[str], channel_set: str) -> list[int]:
    """Return channel indices for a named channel set."""
    target = CHANNEL_SETS[channel_set]
    if target is None:
        return list(range(len(ch_names)))
    name_to_idx = {name: i for i, name in enumerate(ch_names)}
    return [name_to_idx[ch] for ch in target]


def parse_range(arg: str) -> list[int]:
    """Parse comma/hyphen separated subject IDs (e.g. '1', '1-5', '1,3,5-7')."""
    result: list[int] = []
    for part in arg.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"Invalid inverted range '{part}'.")
            result.extend(range(lo, hi + 1))
        else:
            result.append(int(part))
    subjects = sorted(set(result))
    if not subjects or any(not (1 <= s <= N_SUBJECTS) for s in subjects):
        raise ValueError(f"Subjects must be in 1..{N_SUBJECTS}, got '{arg}'.")
    return subjects


def evaluate_subject(subject: int) -> dict[tuple[str, str, int], list[float]]:
    raw_runs = {run: load_raw(subject, run) for run in ACTIVE_RUNS}
    ch_names = list(raw_runs[ACTIVE_RUNS[0]].ch_names)
    ch_indices = {cs: resolve_channel_indices(ch_names, cs) for cs in CHANNEL_SETS}
    exp_ids = sorted(EXPERIMENTS)
    logo = LeaveOneGroupOut()

    scores: dict[tuple[str, str, int], list[float]] = {}
    for band, (lo, hi) in FREQ_BANDS.items():
        run_data = {
            run: extract_epochs(filter_raw(raw, l_freq=lo, h_freq=hi))
            for run, raw in raw_runs.items()
        }
        exp_data = {eid: assemble_experiment_data(run_data, eid) for eid in exp_ids}

        for cs, idx in ch_indices.items():
            for k in N_COMPONENTS_GRID:
                exp_scores = []
                for eid in exp_ids:
                    X, y, groups = exp_data[eid]
                    folds = cross_val_score(
                        make_pipeline(n_components=k),
                        X[:, idx, :],
                        y,
                        groups=groups,
                        cv=logo,
                        error_score="raise",
                    )
                    if not np.isfinite(folds).all():
                        raise RuntimeError(f"Non-finite score on S{subject:03d} exp {eid}")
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
                [band, cs, k, *(f"{v:.4f}" for v in exp_means), f"{mean:.4f}", f"{std:.4f}"]
            )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
