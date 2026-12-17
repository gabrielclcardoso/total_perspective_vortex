"""Unfiltered EEG spectral power and binary class-discriminability (r²)."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.signal import welch

from tpv.config import ACTIVE_RUNS, DEV_SUBJECTS, EXPERIMENTS
from tpv.preprocessing import (
    assemble_experiment_data,
    extract_epochs,
    get_epoch_data_and_labels,
    load_raw,
)


class BandStats(NamedTuple):
    """Multi-subject unfiltered spectral power and per-experiment r² tensors."""

    freqs: np.ndarray
    psd_db: np.ndarray
    r2_by_exp: dict[int, np.ndarray]
    ch_names: list[str]


def psd_to_db(psd: np.ndarray) -> np.ndarray:
    """Convert power spectral density (V²/Hz) to dB / µV²/Hz."""
    return 10.0 * np.log10(np.maximum(psd * 1e12, 1e-12))


def point_biserial_r2(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute vectorized binary r² across (channels, freqs) for labels in {1, 2}."""
    m1, m2 = labels == 1, labels == 2
    n1, n2 = int(m1.sum()), int(m2.sum())
    diff = values[m1].mean(axis=0) - values[m2].mean(axis=0)
    centered = values - values.mean(axis=0, keepdims=True)
    ss_tot = np.sum(centered * centered, axis=0)
    return np.where(ss_tot > 0, (n1 * n2 * diff * diff) / ((n1 + n2) * ss_tot), 0.0)


def _subject_stats(
    subject: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], list[str]]:
    run_psd: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    freqs_sel: np.ndarray | None = None
    ch_names: list[str] = []

    for run in ACTIVE_RUNS:
        raw = load_raw(subject, run)
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        X, y = get_epoch_data_and_labels(extract_epochs(raw))
        nperseg = round(sfreq)
        freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        mask = (freqs >= 1.0) & (freqs <= 75.0)
        freqs_sel = freqs[mask]
        run_psd[run] = (psd_to_db(psd[:, :, mask]), y)

    assert freqs_sel is not None
    subj_psd = np.concatenate([run_psd[r][0] for r in ACTIVE_RUNS], axis=0).mean(axis=0)
    r2_by_exp = {
        exp_id: point_biserial_r2(*assemble_experiment_data(run_psd, exp_id)[:2])
        for exp_id in sorted(EXPERIMENTS)
    }
    return freqs_sel, subj_psd, r2_by_exp, ch_names


def collect_band_stats(subjects: Sequence[int] = DEV_SUBJECTS) -> BandStats:
    """Compute unfiltered spectral statistics across subjects."""
    rows = [_subject_stats(s) for s in subjects]
    return BandStats(
        freqs=rows[0][0],
        psd_db=np.stack([r[1] for r in rows], axis=0),
        r2_by_exp={
            exp_id: np.stack([r[2][exp_id] for r in rows], axis=0)
            for exp_id in sorted(EXPERIMENTS)
        },
        ch_names=rows[0][3],
    )
