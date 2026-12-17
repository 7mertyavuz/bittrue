"""Evaluate candidate inference formats and identify the Pareto frontier."""

from dataclasses import dataclass
from itertools import product
from math import isnan

from .fxp import FxpFormat
from .inference import InferenceFormats, Linear, Sequential
from .metrics import ErrorMetrics, measure


@dataclass(frozen=True)
class SweepPoint:
    formats: InferenceFormats
    cost: float
    error: float
    metrics: ErrorMetrics


def pareto_frontier(points):
    """Minimize both cost and error, retaining tied candidates."""
    ordered = sorted(points, key=lambda point: (point.cost, point.error))
    best_error = float("inf")
    frontier = []
    for point in ordered:
        if not frontier or point.error < best_error or (
            point.cost == frontier[-1].cost and point.error == best_error
        ):
            frontier.append(point)
            best_error = point.error
    return frontier


def sweep(model, inputs, candidates, *, cost=None, error=None):
    """Compare each candidate to one float reference. Default cost sums format widths."""
    reference = model(inputs)
    points = []
    for formats in candidates:
        metrics = measure(reference, model(inputs, formats))
        size = float(cost(formats)) if cost else float(sum(
            fmt.bits for fmt in (formats.activation, formats.weight, formats.state, formats.decay)
        ))
        loss = float(error(metrics)) if error else metrics.rmse
        if isnan(size) or isnan(loss):
            raise ValueError("sweep objectives must not be NaN")
        points.append(SweepPoint(formats, size, loss, metrics))
    return points


def demo_sweep(widths=(4, 6, 8)):
    """Deterministic affine example shared by the CLI and quickstart."""
    model = Sequential((Linear([[0.37, -0.71], [0.18, 0.42]], [0.13, -0.07]),))
    inputs = [[0.83, -0.62], [-0.27, 0.93], [0.51, 0.34]]
    candidates = [
        InferenceFormats(FxpFormat(a, a - 2), FxpFormat(w, w - 2),
                         FxpFormat(8, 6), FxpFormat(8, 7, signed=False))
        for a, w in product(widths, repeat=2)
    ]
    return sweep(model, inputs, candidates, cost=lambda fmt: 2 * fmt.activation.bits + 4 * fmt.weight.bits)
