"""CLI driver for raw frequency-band discovery and filter verification."""

import argparse
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")

from tpv.config import PLOTS_DIR
from tpv.plots_discovery import (
    plot_channel_freq_r2_heatmaps,
    plot_raw_psd_vs_discriminability,
)
from tpv.plots_filter import plot_frequency_domain, plot_time_domain
from tpv.preprocessing import filter_raw, load_raw
from tpv.spectral import collect_band_stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="tpv.visualize")
    parser.add_argument(
        "--verify-filter",
        action="store_true",
        help="Plot raw vs. filtered time & PSD using config.py passband",
    )
    parser.add_argument("--subject", type=int, default=1, help="Subject ID (1–109)")
    parser.add_argument("--run", type=int, default=4, help="Run number (3–14)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify_filter:
        raw = load_raw(args.subject, args.run)
        raw_filt = filter_raw(raw)
        plot_time_domain(
            raw,
            raw_filt,
            PLOTS_DIR / "raw_vs_filtered_time.png",
            subject=args.subject,
            run=args.run,
        )
        plot_frequency_domain(
            raw,
            raw_filt,
            PLOTS_DIR / "raw_vs_filtered_psd.png",
            subject=args.subject,
            run=args.run,
        )
    else:
        stats = collect_band_stats()
        plot_raw_psd_vs_discriminability(
            stats, PLOTS_DIR / "raw_psd_vs_discriminability.png"
        )
        plot_channel_freq_r2_heatmaps(
            stats, PLOTS_DIR / "raw_channel_freq_r2_heatmaps.png"
        )


if __name__ == "__main__":
    main()
