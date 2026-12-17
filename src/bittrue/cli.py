"""Command line interface for quantization, Pareto sweeps, and C++ parity."""

import argparse
import json
from itertools import product
from pathlib import Path
from subprocess import CalledProcessError
import sys

import numpy as np

from .fxp import FxpFormat, ROUNDINGS
from .inference import InferenceFormats, Linear
from .parity import run_cpp_parity
from .svg import render_svg
from .sweep import demo_sweep, pareto_frontier, sweep


def _sweep(args):
    widths = tuple(dict.fromkeys(int(width) for width in args.widths.split(",")))
    if not widths or any(not 2 <= width <= 32 for width in widths):
        raise ValueError("sweep widths must be in [2, 32]")
    if args.linear_npz is None:
        points = demo_sweep(widths)
    else:
        with np.load(args.linear_npz, allow_pickle=False) as arrays:
            inputs = arrays["inputs"]
            weight = arrays["weight"]
            model = Linear(weight, arrays.get("bias", 0.0))
        if weight.ndim != 2 or inputs.ndim < 1 or inputs.shape[-1] != weight.shape[-1]:
            raise ValueError("expected weight (out, in) and inputs (..., in)")
        candidates = (
            InferenceFormats(FxpFormat(a, a - 2), FxpFormat(w, w - 2),
                             FxpFormat(8, 6), FxpFormat(8, 7, signed=False))
            for a, w in product(widths, repeat=2)
        )
        points = sweep(model, inputs, candidates, cost=lambda fmt: (
            (weight.shape[1] + weight.shape[0]) * fmt.activation.bits
            + weight.size * fmt.weight.bits
        ))
    frontier = pareto_frontier(points)
    if args.svg:
        args.svg.write_text(render_svg(points), encoding="utf-8")
    print("act  weight  cost       rmse  pareto")
    for point in sorted(points, key=lambda p: (p.cost, p.error)):
        print(f"{point.formats.activation.bits:>3}  {point.formats.weight.bits:>6}"
              f"  {point.cost:>4g}  {point.error:>9.6f}  {'yes' if point in frontier else '-'}")


def _quantize(args):
    values = json.loads(args.values) if args.values is not None else json.load(sys.stdin)
    fmt = FxpFormat(args.bits, args.frac, not args.unsigned, args.rounding)
    codes = fmt.encode(values)
    print(json.dumps({"codes": codes.tolist(), "values": fmt.decode(codes).tolist()}))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bittrue", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sweep_parser = commands.add_parser("sweep", help="sweep affine inference formats")
    sweep_parser.add_argument("--widths", default="4,6,8", help="comma-separated activation and weight widths")
    sweep_parser.add_argument("--linear-npz", type=Path, help="NPZ with inputs, weight, and optional bias")
    sweep_parser.add_argument("--svg", type=Path, help="write an SVG scatter plot")
    quantize = commands.add_parser("quantize", help="encode JSON numbers or arrays")
    quantize.add_argument("values", nargs="?", help="JSON values (defaults to stdin)")
    quantize.add_argument("--bits", type=int, required=True)
    quantize.add_argument("--frac", type=int, required=True)
    quantize.add_argument("--unsigned", action="store_true")
    quantize.add_argument("--rounding", choices=ROUNDINGS, default=ROUNDINGS[0])
    parity = commands.add_parser("parity-cpp", help="compare Python and C++ integer codes")
    parity.add_argument("--compiler", default="g++")
    args = parser.parse_args(argv)
    try:
        if args.command == "sweep":
            _sweep(args)
        elif args.command == "quantize":
            _quantize(args)
        else:
            print(f"Python/C++ parity passed ({run_cpp_parity(args.compiler)} vectors)")
    except (ValueError, TypeError, KeyError, OSError, CalledProcessError) as error:
        parser.exit(2, f"bittrue: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
