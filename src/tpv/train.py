"""Training: cross_val_score on the whole pipeline, then fit and save it."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score

from tpv.config import (
    ACTIVE_RUNS,
    EXPERIMENTS,
    MODELS_DIR,
    N_SUBJECTS,
    RUN_TO_TASK,
    TASK_RUNS,
)
from tpv.pipeline import create_pipeline
from tpv.preprocessing import assemble_experiment_data, load_and_preprocess_runs


def validate_subject_run(subject: int, run: int) -> None:
    """Validate subject ID (1..109) and task run ID (3..14, excluding baselines)."""
    if not (1 <= subject <= N_SUBJECTS):
        raise ValueError(f"Subject must be between 1 and {N_SUBJECTS}, got {subject}.")
    if run not in RUN_TO_TASK:
        raise ValueError(
            "Run must be a valid task run (3..14, excluding baseline runs 1 and 2), "
            f"got {run}."
        )


def get_model_path(subject: int, run: int) -> Path:
    """Return the joblib path for a trained subject/run pipeline."""
    return MODELS_DIR / f"pipeline_s{subject:03d}_r{run:02d}.joblib"


def train(subject: int, run: int) -> float:
    """Cross-validate on sibling runs, fit final pipeline, and save to disk."""
    validate_subject_run(subject, run)
    train_runs = [r for r in TASK_RUNS[RUN_TO_TASK[run]] if r != run]
    run_parts = [load_and_preprocess_runs(subject, [r])[:2] for r in train_runs]
    X = np.concatenate([part[0] for part in run_parts], axis=0)
    y = np.concatenate([part[1] for part in run_parts], axis=0)

    cv = StratifiedKFold(n_splits=5, shuffle=True)
    scores = cross_val_score(
        create_pipeline(),
        X,
        y,
        cv=cv,
        error_score="raise",  # type: ignore[arg-type]
    )

    pipeline = create_pipeline().fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, get_model_path(subject, run))

    scores_str = " ".join(f"{s:.4f}" for s in scores)
    mean_score = float(scores.mean())
    print(f"[{scores_str}]")
    print(f"cross_val_score: {mean_score:.4f}")
    return mean_score


def _evaluate_subject(subject: int) -> list[float]:
    """Evaluate all 6 experiments for a single subject using LeaveOneGroupOut CV."""
    run_data: dict[int, tuple[np.ndarray, np.ndarray]] = {
        run: load_and_preprocess_runs(subject, [run])[:2] for run in ACTIVE_RUNS
    }

    logo = LeaveOneGroupOut()
    exp_scores: list[float] = []
    for exp_id in sorted(EXPERIMENTS):
        X, y, groups = assemble_experiment_data(run_data, exp_id)
        folds = cross_val_score(
            create_pipeline(),
            X,
            y,
            groups=groups,
            cv=logo,
            error_score="raise",  # type: ignore[arg-type]
        )
        exp_scores.append(float(folds.mean()))

    return exp_scores


def evaluate_all() -> float:
    """Evaluate all experiments across all subjects in parallel and print summary."""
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
