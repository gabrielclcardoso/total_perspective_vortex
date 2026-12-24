"""Unfiltered multi-subject frequency-band discovery plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from tpv.config import EXPERIMENTS
from tpv.preprocessing import resolve_channel_indices
from tpv.spectral import BandStats

EXP_COLORS = ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02")
HEATMAP_TICKS = ("FC3", "C3", "Cz", "C4", "CP3", "CP4", "Fz", "T7", "Pz", "Oz")
HEATMAP_REGIONS = (
    (10.0, "Sensorimotor\n(0–20)"),
    (29.0, "Frontal\n(21–37)"),
    (41.5, "Temporal\n(38–45)"),
    (54.5, "Parietal/Occ.\n(46–63)"),
)


def _draw_band_lines(ax: Axes, *, label_bands: bool = False) -> None:
    kw = {"transform": ax.get_xaxis_transform(), "va": "top", "color": "#444444"}
    for freq in (4.0, 8.0, 12.0, 30.0, 60.0):
        ax.axvline(freq, color="#555555", linestyle=":", lw=0.9, alpha=0.65)
    if not label_bands:
        return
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


def plot_raw_psd_vs_discriminability(stats: BandStats, out_path: Path) -> None:
    """Plot grand-average raw PSD alongside 6-experiment top-6 channel r²."""
    freqs, fmax = stats.freqs, float(stats.freqs[-1])
    core_idx = resolve_channel_indices(stats.ch_names, "motor_core_9")
    fig, (ax_psd, ax_r2) = plt.subplots(
        2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15]}
    )

    for vals, color, label, ls in (
        (stats.psd_db.mean(axis=1), "#1f77b4", "all_64 mean (±1 SD)", "-"),
        (
            stats.psd_db[:, core_idx, :].mean(axis=1),
            "#d62728",
            "motor_core_9 mean (±1 SD)",
            "--",
        ),
    ):
        mean = vals.mean(axis=0)
        std = vals.std(axis=0, ddof=1) if len(vals) > 1 else np.zeros_like(mean)
        ax_psd.plot(freqs, mean, color=color, lw=1.9, linestyle=ls, label=label)
        ax_psd.fill_between(freqs, mean - std, mean + std, color=color, alpha=0.15)

    _draw_band_lines(ax_psd, label_bands=True)
    ax_psd.set_title(
        f"Grand-Average Unfiltered Raw PSD (n = {len(stats.psd_db)} subjects)",
        fontsize=11,
        fontweight="bold",
    )
    ax_psd.set_ylabel("Raw PSD (dB / µV²/Hz)")
    ax_psd.grid(True, linestyle=":", alpha=0.55)
    ax_psd.legend(loc="upper right", fontsize=9)

    curves = []
    for exp_id in sorted(stats.r2_by_exp):
        curve = (
            np.sort(stats.r2_by_exp[exp_id], axis=1)[:, -6:, :]
            .mean(axis=1)
            .mean(axis=0)
        )
        curves.append(curve)
        ax_r2.plot(
            freqs,
            curve,
            color=EXP_COLORS[exp_id % len(EXP_COLORS)],
            lw=1.5,
            alpha=0.85,
            label=f"Exp {exp_id}: {EXPERIMENTS[exp_id].name}",
        )

    ax_r2.plot(
        freqs,
        np.mean(curves, axis=0),
        color="black",
        lw=2.6,
        label="6-Exp Grand Mean (top-6 ch)",
    )
    _draw_band_lines(ax_r2)
    ax_r2.set_title(
        "Unfiltered Class Separability r²(f) Across All 6 Experiments",
        fontsize=11,
        fontweight="bold",
    )
    ax_r2.set_xlabel("Frequency (Hz)")
    ax_r2.set_ylabel("Discriminability (mean top-6 ch r²)")
    ax_r2.set_xlim(float(freqs[0]), fmax)
    ax_r2.set_ylim(bottom=0.0)
    ax_r2.grid(True, linestyle=":", alpha=0.55)
    ax_r2.legend(loc="upper right", fontsize=8.5, ncol=2)

    fig.suptitle(
        "Raw Spectral Power vs. Task Discriminability (No Pre-Filtering)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_channel_freq_r2_heatmaps(stats: BandStats, out_path: Path) -> None:
    """Plot 64-channel × frequency r² heatmaps across all 6 experiments."""
    mask = stats.freqs <= 65.0
    f_plot = stats.freqs[mask]
    mean_maps = {
        exp_id: stats.r2_by_exp[exp_id][:, :, mask].mean(axis=0)
        for exp_id in sorted(stats.r2_by_exp)
    }
    vmax = max(float(np.percentile(np.stack(list(mean_maps.values())), 99.5)), 1e-4)
    ticks = [
        (stats.ch_names.index(ch), ch) for ch in HEATMAP_TICKS if ch in stats.ch_names
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), sharex=True, sharey=True)
    im = None
    for idx, (ax, exp_id) in enumerate(
        zip(axes.ravel(), sorted(mean_maps), strict=True)
    ):
        im = ax.imshow(
            mean_maps[exp_id],
            aspect="auto",
            origin="upper",
            extent=[
                float(f_plot[0]),
                float(f_plot[-1]),
                len(stats.ch_names) - 0.5,
                -0.5,
            ],
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        for b in (20.5, 37.5, 45.5):
            ax.axhline(b, color="white", linestyle="--", lw=0.9, alpha=0.8)
        for f_ref in (8.0, 12.0, 30.0, 60.0):
            ax.axvline(f_ref, color="cyan", linestyle=":", lw=0.9, alpha=0.7)
        ax.set_title(
            f"Exp {exp_id}: {EXPERIMENTS[exp_id].name}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_yticks([i for i, _ in ticks])
        ax.set_yticklabels([name for _, name in ticks], fontsize=8)
        if idx >= 3:
            ax.set_xlabel("Frequency (Hz)")
        if idx % 3 == 0:
            ax.set_ylabel("Electrode (Standardized Order)")
        if idx % 3 == 2:
            for y_pos, reg in HEATMAP_REGIONS:
                ax.text(
                    65.8,
                    y_pos,
                    reg,
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color="#333333",
                )

    if im is not None:
        fig.colorbar(
            im,
            cax=fig.add_axes((0.92, 0.14, 0.015, 0.74)),
            label="Cross-Subject Mean r²",
        )
    fig.suptitle(
        f"Channel × Frequency Discriminability Heatmaps (n = {len(stats.psd_db)} subjects, Unfiltered 1–65 Hz)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(
        left=0.06, right=0.85, top=0.91, bottom=0.08, wspace=0.14, hspace=0.18
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
