"""Command-line interface matching the subject's examples.

python mybci.py <subject> <run> train
python mybci.py <subject> <run> predict
python mybci.py                      # evaluate all subjects / experiments
"""

import argparse
import os
from collections.abc import Sequence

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
    from tpv.predict import predict
    from tpv.train import evaluate_all, train

    try:
        if args.mode is None:
            evaluate_all()
        elif args.mode == "train":
            train(args.subject, args.run)
        else:
            predict(args.subject, args.run)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
