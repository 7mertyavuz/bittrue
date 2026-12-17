"""Run with python examples/quickstart.py after installing bittrue."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from bittrue import FxpFormat
from bittrue.inference import Conv1D, InferenceFormats, LIF, Sequential
from bittrue.svg import render_svg
from bittrue.sweep import pareto_frontier, sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, help="write the Pareto plot to this file")
    args = parser.parse_args()

    model = Sequential((Conv1D([[[0.33], [0.69]]], bias=0.09, padding=1),
                        LIF(decay=0.61, threshold=0.95)))
    inputs = np.random.default_rng(42).uniform(0, 1, size=(4, 12, 1))
    candidates = (
        InferenceFormats(FxpFormat(a, a - 2), FxpFormat(w, w - 2),
                         FxpFormat(s, s - 2), FxpFormat(8, 8, signed=False))
        for a, w, s in product((4, 6, 8), repeat=3)
    )
    points = sweep(model, inputs, candidates, error=lambda metrics: metrics.mae)
    print(f"Float reference spikes: {model(inputs).sum()}")
    for point in pareto_frontier(points):
        fmt = point.formats
        print(f"activation={fmt.activation.bits} weight={fmt.weight.bits} state={fmt.state.bits}"
              f" cost={point.cost:g} spike disagreement={point.error:.2%}")
    if args.svg:
        args.svg.write_text(render_svg(points, title="Conv1D → LIF quantization"), encoding="utf-8")


if __name__ == "__main__":
    main()
