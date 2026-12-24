"""Post-decision filter verification plots driven by config.py constants."""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from tpv.config import H_FREQ, L_FREQ
from tpv.spectral import psd_to_db

CHANNELS = ("C3", "Cz", "C4")
EVENT_COLORS = {"T0": "#7f7f7f", "T1": "#2ca02c", "T2": "#ff7f0e"}


def _recording_tag(subject: int | None, run: int | None) -> str:
    if subject is not None and run is not None:
        return f" — S{subject:03d} R{run:02d}"
    return ""


def plot_time_domain(
    raw: mne.io.BaseRaw,
    raw_filt: mne.io.BaseRaw,
    out_path: Path,
    subject: int | None = None,
    run: int | None = None,
) -> None:
    """Save 0–12s side-by-side raw vs. filtered traces for C3/Cz/C4."""
    t_end = min(12.0, raw.times[-1])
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
        if o + d >= 0.0 and o <= t_end
    ]

    fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(14, 6.9), sharex=True)
    for i, ch in enumerate(CHANNELS):
        axes[i, 0].plot(times, raw_data[i] * 1e6, color="#1f77b4", lw=0.9)
        axes[i, 0].set_ylabel(f"{ch} (µV)", fontweight="bold")
        axes[i, 1].plot(times, filt_data[i] * 1e6, color="#d62728", lw=0.9)
        if i == 0:
            axes[i, 0].set_title(
                "Raw Signal (Unfiltered)", fontsize=11, fontweight="bold"
            )
            axes[i, 1].set_title(
                f"Filtered Signal ({L_FREQ:.0f}–{H_FREQ:.0f} Hz)",
                fontsize=11,
                fontweight="bold",
            )
        for ax in axes[i]:
            ax.grid(True, linestyle=":", alpha=0.6)
            y_top = ax.get_ylim()[1] * 0.75
            for onset, dur, desc in events:
                col = EVENT_COLORS.get(desc, "#9467bd")
                ax.axvspan(
                    max(onset, 0.0), min(onset + dur, t_end), color=col, alpha=0.15
                )
                ax.axvline(onset, color=col, linestyle="--", alpha=0.7, lw=1.0)
                ax.text(
                    onset + 0.05, y_top, desc, color=col, fontweight="bold", fontsize=8
                )

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(
        f"Time-Domain Waveforms (Raw vs. Bandpass [0.0s – {t_end:.1f}s]){_recording_tag(subject, run)}",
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
    subject: int | None = None,
    run: int | None = None,
) -> None:
    """Save raw vs. filtered Welch PSD comparison for C3/Cz/C4."""
    fmax = raw.info["sfreq"] / 2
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
    p_raw_db = psd_to_db(p_raw)
    p_filt, _ = raw_filt.compute_psd(**psd_kw).get_data(return_freqs=True)
    p_filt_db = psd_to_db(p_filt)

    fig, axes = plt.subplots(1, len(spec_raw.ch_names), figsize=(15, 4.5), sharey=True)
    for i, (ax, ch) in enumerate(
        zip(np.atleast_1d(axes), spec_raw.ch_names, strict=True)
    ):
        ax.plot(
            freqs,
            p_raw_db[i],
            label="Raw (Unfiltered)",
            color="#1f77b4",
            lw=1.5,
            alpha=0.75,
        )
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
            kw = {
                "transform": ax.get_xaxis_transform(),
                "va": "top",
                "color": "#444444",
            }
            ax.text(59.3, 0.96, "60 Hz", ha="right", fontsize=8, **kw)
            for lo, hi, label in (
                (1.0, 4.0, "δ"),
                (4.0, 8.0, "θ"),
                (8.0, 12.0, "μ"),
                (12.0, 30.0, "β"),
                (30.0, 60.0, "γ"),
            ):
                ax.text(
                    0.5 * (lo + hi),
                    0.96,
                    label,
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                    **kw,
                )
            ax.set_ylabel("PSD (dB / µV²/Hz)")
        ax.set_title(f"Channel {ch} - Power Spectrum", fontweight="bold", fontsize=11)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(0.0, fmax)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        f"Frequency Domain: Welch Power Spectral Density (Raw vs. Filtered){_recording_tag(subject, run)}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
