#!/usr/bin/env python3
"""Entry point required by the subject.

Usage:
    python mybci.py <subject> <run> train
    python mybci.py <subject> <run> predict
    python mybci.py
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

# Prevent BLAS/OpenMP thread oversubscription inside ProcessPoolExecutor
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mybci")
    parser.add_argument("subject", type=int, nargs="?")
    parser.add_argument("run", type=int, nargs="?")
    parser.add_argument("mode", choices=["train", "predict"], nargs="?")
    args = parser.parse_args(argv)

    given = [args.subject, args.run, args.mode]
    if any(v is not None for v in given) and None in given:
        parser.error("provide either no arguments or <subject> <run> <mode>")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    from predict import predict
    from train import evaluate_all, train

    try:
        if args.mode is None:
            evaluate_all()
        elif args.mode == "train":
            train(args.subject, args.run)
        else:
            predict(args.subject, args.run)
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
