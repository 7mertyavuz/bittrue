"""Render a Pareto scatter plot using only the standard library."""

from html import escape
from math import isfinite

from .sweep import pareto_frontier


def render_svg(points, *, title="Quantization Pareto frontier"):
    points = tuple(points)
    if not points or any(not (isfinite(p.cost) and isfinite(p.error)) for p in points):
        raise ValueError("SVG rendering requires nonempty, finite sweep results")
    costs = [p.cost for p in points]
    errors = [p.error for p in points]
    left, right, top, bottom = 88, 614, 68, 337

    def scale(value, values):
        low, high = min(values), max(values)
        return (value - low) / (high - low) if high != low else 0.5

    def coordinate(point):
        return (left + (right - left) * scale(point.cost, costs),
                bottom - (bottom - top) * scale(point.error, errors))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 400" role="img"',
        ' aria-labelledby="title">',
        f'<title id="title">{escape(title)}</title>',
        '<rect width="650" height="400" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" fill="#172554">',
        f'<text x="325" y="34" text-anchor="middle" font-size="19">{escape(title)}</text>',
        f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#64748b"/>',
        '<text x="350" y="389" text-anchor="middle">Cost</text>',
        '<text transform="translate(18 205) rotate(-90)" text-anchor="middle">Error</text>',
    ]
    for values, start, end, horizontal in (
        (costs, left, right, True), (errors, bottom, top, False)
    ):
        low, high = min(values), max(values)
        ticks = (low,) if low == high else (low, low / 2 + high / 2, high)
        for tick in ticks:
            position = start + (end - start) * scale(tick, values)
            x, y, anchor = (position, bottom + 20, "middle") if horizontal else (left - 8, position + 4, "end")
            parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="11">{tick:.4g}</text>')
    frontier = pareto_frontier(points)
    path = " ".join(f"{x:.2f},{y:.2f}" for x, y in map(coordinate, frontier))
    parts.append(f'<polyline points="{path}" fill="none" stroke="#0f766e" stroke-width="2"/>')
    for point in points:
        x, y = coordinate(point)
        color = "#0f766e" if point in frontier else "#94a3b8"
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}">'
                     f'<title>Cost {point.cost:g}, error {point.error:.6g}</title></circle>')
    return "\n".join([*parts, "</g></svg>", ""])
