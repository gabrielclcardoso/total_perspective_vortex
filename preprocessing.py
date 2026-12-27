"""EEG loading, AWS S3 caching, bandpass filtering, and epoch/experiment assembly."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mne
import numpy as np

# Paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = ROOT_DIR / "plots"

# Dataset and empirically selected pipeline parameters (see docs/benchmark_protocol.md)
N_SUBJECTS = 109
MONTAGE_NAME = "colin27_1005"
S3_BASE_URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"

L_FREQ = 8.0
H_FREQ = 30.0
FIR_DESIGN = "firwin"
FIR_WINDOW = "hamming"
N_COMPONENTS = 8

T_MIN = 0.0
T_MAX = 4.0
EVENT_IDS = {"T1": 1, "T2": 2}
STREAM_DELAY_S = 2.0

# 12 active motor runs (runs 1-2 are resting baselines)
TASK_RUNS: dict[int, tuple[int, ...]] = {
    1: (3, 7, 11),   # Real left vs. right fist
    2: (4, 8, 12),   # Imagined left vs. right fist
    3: (5, 9, 13),   # Real both fists vs. both feet
    4: (6, 10, 14),  # Imagined both fists vs. both feet
}
RUN_TO_TASK: dict[int, int] = {
    run: task for task, runs in TASK_RUNS.items() for run in runs
}
ACTIVE_RUNS: tuple[int, ...] = tuple(range(3, 15))


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one of the 6 binary classification experiments."""

    exp_id: int
    name: str
    mode: Literal["cue", "run_pair"]
    blocks: tuple[tuple[int, ...], ...]
    class1_runs: tuple[int, ...] = ()


EXPERIMENTS: dict[int, ExperimentSpec] = {
    0: ExperimentSpec(0, "Real Left vs. Right Fist", "cue", ((3,), (7,), (11,))),
    1: ExperimentSpec(1, "Imagined Left vs. Right Fist", "cue", ((4,), (8,), (12,))),
    2: ExperimentSpec(2, "Real Both Fists vs. Both Feet", "cue", ((5,), (9,), (13,))),
    3: ExperimentSpec(
        3, "Imagined Both Fists vs. Both Feet", "cue", ((6,), (10,), (14,))
    ),
    4: ExperimentSpec(
        4,
        "Real vs. Imagined (Hands)",
        "run_pair",
        ((3, 4), (7, 8), (11, 12)),
        class1_runs=TASK_RUNS[1],
    ),
    5: ExperimentSpec(
        5,
        "Real vs. Imagined (Fists/Feet)",
        "run_pair",
        ((5, 6), (9, 10), (13, 14)),
        class1_runs=TASK_RUNS[3],
    ),
}


def validate_subject_run(
    subject: int, run: int, *, allow_baseline: bool = False
) -> None:
    """Validate subject ID (1..109) and run ID (3..14, or 1..14 if baseline allowed)."""
    if not (1 <= subject <= N_SUBJECTS):
        raise ValueError(f"Subject must be between 1 and {N_SUBJECTS}, got {subject}.")
    valid_runs = range(1, 15) if allow_baseline else RUN_TO_TASK
    if run not in valid_runs:
        expected = "1..14" if allow_baseline else "3..14 (excluding baselines 1 and 2)"
        raise ValueError(f"Run must be in {expected}, got {run}.")


def ensure_edf(subject: int, run: int) -> Path:
    """Return local EDF path, downloading atomically from the AWS S3 mirror if missing."""
    dest = (
        DATA_DIR
        / "MNE-eegbci-data"
        / "files"
        / "eegmmidb"
        / "1.0.0"
        / f"S{subject:03d}"
        / f"S{subject:03d}R{run:02d}.edf"
    )
    if dest.exists() and dest.stat().st_size > 1000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE_URL}/S{subject:03d}/S{subject:03d}R{run:02d}.edf"
    tmp_fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".edf.part")
    try:
        with os.fdopen(tmp_fd, "wb") as out_f, urllib.request.urlopen(
            url, timeout=30
        ) as resp:
            shutil.copyfileobj(resp, out_f)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dest


def load_raw(subject: int, run: int, *, preload: bool = True) -> mne.io.BaseRaw:
    """Load a PhysioNet EEGBCI EDF recording with MNE and standard 10-10 montage."""
    edf_path = ensure_edf(subject, run)
    raw = mne.io.read_raw_edf(edf_path, preload=preload, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage(
        mne.channels.make_standard_montage(MONTAGE_NAME), on_missing="ignore"
    )
    return raw


def filter_raw(
    raw: mne.io.BaseRaw, l_freq: float = L_FREQ, h_freq: float = H_FREQ
) -> mne.io.BaseRaw:
    """Apply zero-phase FIR Hamming bandpass filter to continuous EEG data."""
    filtered = raw.copy()
    filtered.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        fir_design=FIR_DESIGN,
        fir_window=FIR_WINDOW,
        skip_by_annotation="edge",
        verbose=False,
    )
    return filtered


def extract_epochs(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    """Slice active cue epochs (T1 -> 1, T2 -> 2; T0 rest dropped) into (X, y)."""
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_IDS, verbose=False)
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=EVENT_IDS,
        tmin=T_MIN,
        tmax=T_MAX,
        proj=False,
        baseline=None,
        preload=True,
        verbose=False,
    )
    return epochs.get_data(copy=True), epochs.events[:, 2].astype(int)


def load_run_epochs(
    subject: int, run: int, l_freq: float = L_FREQ, h_freq: float = H_FREQ
) -> tuple[np.ndarray, np.ndarray]:
    """Load, bandpass-filter, and epoch a single run into (X, y)."""
    raw = load_raw(subject, run)
    return extract_epochs(filter_raw(raw, l_freq=l_freq, h_freq=h_freq))


def assemble_experiment_data(
    run_data: dict[int, tuple[np.ndarray, np.ndarray]], exp_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (X, y, groups) for one of the 6 binary experiments."""
    spec = EXPERIMENTS[exp_id]
    X_parts, y_parts, group_parts = [], [], []
    for group_idx, block_runs in enumerate(spec.blocks):
        for run in block_runs:
            X_r, y_r = run_data[run]
            if spec.mode == "cue":
                y_block = y_r
            else:
                label = 1 if run in spec.class1_runs else 2
                y_block = np.full(len(y_r), label, dtype=int)
            X_parts.append(X_r)
            y_parts.append(y_block)
            group_parts.append(np.full(len(y_block), group_idx, dtype=int))
    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(group_parts, axis=0),
    )
