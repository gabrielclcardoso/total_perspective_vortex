#!/usr/bin/env python3
"""Section V.1.1 visualization: raw vs. bandpass-filtered EEG time & PSD plots."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

from preprocessing import H_FREQ, L_FREQ, PLOTS_DIR, filter_raw, load_raw, validate_subject_run

CHANNELS = ("C3", "Cz", "C4")
EVENT_COLORS = {"T0": "#7f7f7f", "T1": "#2ca02c", "T2": "#ff7f0e"}


def plot_time_domain(
    raw: mne.io.BaseRaw,
    raw_filt: mne.io.BaseRaw,
    out_path: Path,
    subject: int,
    run: int,
) -> None:
    """Save 0–12s side-by-side raw vs. filtered waveforms for C3/Cz/C4."""
    t_end = min(12.0, float(raw.times[-1]))
    s_idx, e_idx = raw.time_as_index([0.0, t_end])
    raw_data, times = raw[list(CHANNELS), s_idx:e_idx]
    filt_data, _ = raw_filt[list(CHANNELS), s_idx:e_idx]
    events = [
        (float(o), float(d), desc)
        for o, d, desc in zip(
            raw.annotations.onset,
            raw.annotations.duration,
            raw.annotations.description,
            strict=True,
        )
        if o + d >= 0.0 and o < t_end
    ]

    fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(14, 6.9), sharex=True)
    for i, ch in enumerate(CHANNELS):
        axes[i, 0].plot(times, raw_data[i] * 1e6, color="#1f77b4", lw=0.9)
        axes[i, 0].set_ylabel(f"{ch} (µV)", fontweight="bold")
        axes[i, 1].plot(times, filt_data[i] * 1e6, color="#d62728", lw=0.9)
        if i == 0:
            axes[i, 0].set_title("Raw Signal (Unfiltered)", fontweight="bold")
            axes[i, 1].set_title(
                f"Filtered Signal ({L_FREQ:.0f}–{H_FREQ:.0f} Hz)", fontweight="bold"
            )
        for ax in axes[i]:
            ax.grid(True, linestyle=":", alpha=0.6)
            y_top = ax.get_ylim()[1] * 0.75
            for onset, dur, desc in events:
                col = EVENT_COLORS.get(desc, "#9467bd")
                ax.axvspan(max(onset, 0.0), min(onset + dur, t_end), color=col, alpha=0.15)
                ax.axvline(onset, color=col, linestyle="--", alpha=0.7, lw=1.0)
                if onset + 0.05 < t_end:
                    ax.text(onset + 0.05, y_top, desc, color=col, fontweight="bold", fontsize=8)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(
        f"Time-Domain Waveforms (Raw vs. Bandpass [0.0s – {t_end:.1f}s]) — S{subject:03d} R{run:02d}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_frequency_domain(
    raw: mne.io.BaseRaw,
    raw_filt: mne.io.BaseRaw,
    out_path: Path,
    subject: int,
    run: int,
) -> None:
    """Save raw vs. filtered Welch PSD comparison for C3/Cz/C4."""
    fmax = float(raw.info["sfreq"]) / 2.0
    psd_kw = {
        "method": "welch",
        "picks": list(CHANNELS),
        "fmin": 0.0,
        "fmax": fmax,
        "n_fft": 256,
        "verbose": False,
    }
    spec_raw = raw.compute_psd(**psd_kw)
    p_raw, freqs = spec_raw.get_data(return_freqs=True)
    p_filt, _ = raw_filt.compute_psd(**psd_kw).get_data(return_freqs=True)
    p_raw_db = 10.0 * np.log10(np.maximum(p_raw * 1e12, 1e-12))
    p_filt_db = 10.0 * np.log10(np.maximum(p_filt * 1e12, 1e-12))

    fig, axes = plt.subplots(1, len(spec_raw.ch_names), figsize=(15, 4.5), sharey=True)
    for i, (ax, ch) in enumerate(zip(np.atleast_1d(axes), spec_raw.ch_names, strict=True)):
        ax.plot(freqs, p_raw_db[i], label="Raw (Unfiltered)", color="#1f77b4", lw=1.5, alpha=0.75)
        ax.plot(
            freqs,
            p_filt_db[i],
            label=f"Filtered ({L_FREQ:.0f}–{H_FREQ:.0f} Hz)",
            color="#d62728",
            lw=1.8,
        )
        ax.axvspan(
            L_FREQ,
            H_FREQ,
            color="gold",
            alpha=0.15,
            label=f"Passband [{L_FREQ:.0f}–{H_FREQ:.0f} Hz]",
        )
        for freq in (4.0, 8.0, 12.0, 30.0, 60.0):
            ax.axvline(freq, color="#555555", linestyle=":", lw=0.9, alpha=0.65)
        if i == 0:
            ax.set_ylabel("PSD (dB / µV²/Hz)")
        ax.set_title(f"Channel {ch} — Power Spectrum", fontweight="bold")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(0.0, fmax)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        f"Welch Power Spectral Density (Raw vs. Filtered) — S{subject:03d} R{run:02d}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="visualize")
    parser.add_argument("--subject", type=int, default=1, help="Subject ID (1–109)")
    parser.add_argument("--run", type=int, default=4, help="Run number (1–14)")
    args = parser.parse_args(argv)

    try:
        validate_subject_run(args.subject, args.run, allow_baseline=True)
        raw = load_raw(args.subject, args.run)
        raw_filt = filter_raw(raw)
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        time_path = PLOTS_DIR / "raw_vs_filtered_time.png"
        psd_path = PLOTS_DIR / "raw_vs_filtered_psd.png"
        plot_time_domain(raw, raw_filt, time_path, args.subject, args.run)
        plot_frequency_domain(raw, raw_filt, psd_path, args.subject, args.run)
        print(f"Saved {time_path} and {psd_path}")
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
