"""Prediction: playback a file as a simulated stream (no mne-realtime)."""

import time

import joblib
import mne
import numpy as np
from sklearn.pipeline import Pipeline

from tpv.config import FIR_DESIGN, FIR_WINDOW, H_FREQ, L_FREQ, STREAM_DELAY_S
from tpv.preprocessing import extract_epochs, get_epoch_data_and_labels, load_raw
from tpv.train import get_model_path, validate_subject_run


def predict(subject: int, run: int) -> float:
    """Simulate real-time epoch-by-epoch filtering and prediction on an unseen run."""
    validate_subject_run(subject, run)
    model_path = get_model_path(subject, run)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run 'python mybci.py {subject} {run} train' first."
        )

    pipeline: Pipeline = joblib.load(model_path)

    raw = load_raw(subject, run)
    sfreq = float(raw.info["sfreq"])
    epochs = extract_epochs(raw)
    X_raw, y_true = get_epoch_data_and_labels(epochs)

    print("epoch nb: [prediction] [truth] equal?")
    correct = 0
    max_latency = 0.0
    for i in range(len(X_raw)):
        t0 = time.perf_counter()
        chunk_filtered = mne.filter.filter_data(
            X_raw[i],
            sfreq=sfreq,
            l_freq=L_FREQ,
            h_freq=H_FREQ,
            fir_design=FIR_DESIGN,
            fir_window=FIR_WINDOW,
            verbose=False,
        )
        pred = int(pipeline.predict(chunk_filtered[np.newaxis, ...])[0])
        elapsed = time.perf_counter() - t0
        max_latency = max(max_latency, elapsed)
        if elapsed >= STREAM_DELAY_S:
            raise RuntimeError(
                f"Epoch {i:02d} prediction took {elapsed:.4f}s "
                f"(exceeds {STREAM_DELAY_S:.1f}s limit)"
            )
        truth = int(y_true[i])
        is_equal = pred == truth
        correct += int(is_equal)
        print(f"epoch {i:02d}: [{pred}] [{truth}] {is_equal}")

    accuracy = correct / len(y_true)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Max latency: {max_latency:.4f}s (< {STREAM_DELAY_S:.1f}s)")
    return accuracy
