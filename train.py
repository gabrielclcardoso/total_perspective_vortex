"""Training (cross_val_score + fit) and full 109-subject × 6-experiment evaluation."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score

from csp import make_pipeline
from preprocessing import (
    ACTIVE_RUNS,
    EXPERIMENTS,
    MODELS_DIR,
    N_SUBJECTS,
    RUN_TO_TASK,
    TASK_RUNS,
    assemble_experiment_data,
    load_run_epochs,
    validate_subject_run,
)


def get_model_path(subject: int, run: int) -> Path:
    """Return the joblib path for a trained subject/run pipeline."""
    return MODELS_DIR / f"pipeline_s{subject:03d}_r{run:02d}.joblib"


def train(subject: int, run: int) -> float:
    """Cross-validate on sibling runs, fit final pipeline, and save to disk."""
    validate_subject_run(subject, run)
    train_runs = [r for r in TASK_RUNS[RUN_TO_TASK[run]] if r != run]
    parts = [load_run_epochs(subject, r) for r in train_runs]
    X = np.concatenate([p[0] for p in parts], axis=0)
    y = np.concatenate([p[1] for p in parts], axis=0)

    cv = StratifiedKFold(n_splits=5, shuffle=True)
    scores = cross_val_score(make_pipeline(), X, y, cv=cv, error_score="raise")

    pipeline = make_pipeline().fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, get_model_path(subject, run))

    mean_score = float(scores.mean())
    print("[" + " ".join(f"{s:.4f}" for s in scores) + "]")
    print(f"cross_val_score: {mean_score:.4f}")
    return mean_score


def _evaluate_subject(subject: int) -> list[float]:
    """Evaluate all 6 experiments for one subject using LeaveOneGroupOut CV."""
    run_data = {run: load_run_epochs(subject, run) for run in ACTIVE_RUNS}
    logo = LeaveOneGroupOut()
    exp_scores: list[float] = []
    for exp_id in sorted(EXPERIMENTS):
        X, y, groups = assemble_experiment_data(run_data, exp_id)
        folds = cross_val_score(
            make_pipeline(), X, y, groups=groups, cv=logo, error_score="raise"
        )
        exp_scores.append(float(folds.mean()))
    return exp_scores


def evaluate_all() -> float:
    """Evaluate all 6 experiments across all 109 subjects in parallel."""
    subjects = range(1, N_SUBJECTS + 1)
    with ProcessPoolExecutor() as pool:
        mat = np.array(list(pool.map(_evaluate_subject, subjects)), dtype=float)

    exp_ids = sorted(EXPERIMENTS)
    for exp_idx, exp_id in enumerate(exp_ids):
        for subj_idx, subject in enumerate(subjects):
            print(
                f"experiment {exp_id}: subject {subject:03d}: "
                f"accuracy = {mat[subj_idx, exp_idx]:.4f}"
            )

    print(
        "\nMean accuracy of the six different experiments for all "
        f"{len(subjects)} subjects:"
    )
    exp_means = mat.mean(axis=0)
    for exp_idx, exp_id in enumerate(exp_ids):
        print(f"experiment {exp_id}: accuracy = {exp_means[exp_idx]:.4f}")

    overall_mean = float(exp_means.mean())
    print(f"\nMean accuracy of {len(exp_ids)} experiments: {overall_mean:.4f}")
    return overall_mean
