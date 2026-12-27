"""Prediction: on-demand EDF playback stream with strict <2s per-chunk latency."""

from __future__ import annotations

import time

import joblib
import mne
import numpy as np
from sklearn.pipeline import Pipeline

from preprocessing import (
    EVENT_IDS,
    FIR_DESIGN,
    FIR_WINDOW,
    H_FREQ,
    L_FREQ,
    STREAM_DELAY_S,
    T_MAX,
    T_MIN,
    load_raw,
    validate_subject_run,
)
from train import get_model_path


def predict(subject: int, run: int) -> float:
    """Stream epochs on demand from an unseen EDF file and classify within 2s each."""
    validate_subject_run(subject, run)
    model_path = get_model_path(subject, run)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run 'python mybci.py {subject} {run} train' first."
        )

    pipeline: Pipeline = joblib.load(model_path)

    # Open without preloading so each 4.0s chunk is read on demand during playback
    raw = load_raw(subject, run, preload=False)
    sfreq = float(raw.info["sfreq"])
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_IDS, verbose=False)
    start_offset = int(round(T_MIN * sfreq))
    n_samples = int(round((T_MAX - T_MIN) * sfreq)) + 1

    stream_events = [
        (int(onset) + start_offset, int(label))
        for onset, _, label in events
        if int(onset) + start_offset >= 0
        and int(onset) + start_offset + n_samples <= raw.n_times
    ]
    if not stream_events:
        raise ValueError(f"No complete task epochs found in S{subject:03d}R{run:02d}.")

    print("epoch nb: [prediction] [truth] equal?")
    correct = 0
    max_latency = 0.0
    for idx, (start, truth) in enumerate(stream_events):
        chunk = raw.get_data(start=start, stop=start + n_samples)

        t0 = time.perf_counter()
        # Filter each incoming chunk independently so future data never leaks in
        chunk_filt = mne.filter.filter_data(
            chunk,
            sfreq=sfreq,
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            fir_design=FIR_DESIGN,
            fir_window=FIR_WINDOW,
            verbose=False,
        )
        pred = int(pipeline.predict(chunk_filt[np.newaxis, ...])[0])
        elapsed = time.perf_counter() - t0
        max_latency = max(max_latency, elapsed)
        if elapsed >= STREAM_DELAY_S:
            raise RuntimeError(
                f"Epoch {idx:02d} prediction took {elapsed:.4f}s "
                f"(exceeds {STREAM_DELAY_S:.1f}s limit)"
            )

        is_equal = pred == truth
        correct += int(is_equal)
        print(f"epoch {idx:02d}: [{pred}] [{truth}] {is_equal}")

    accuracy = correct / len(stream_events)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Max latency: {max_latency:.4f}s (< {STREAM_DELAY_S:.1f}s)")
    return accuracy
