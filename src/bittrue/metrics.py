"""Error and signal-to-noise metrics for quantization experiments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErrorMetrics:
    mae: float
    rmse: float
    max_abs: float
    snr_db: float
    sqnr_db: float


def measure(reference, observed) -> ErrorMetrics:
    """Measure equal-shaped finite tensors. SQNR equals SNR for quantization error."""
    if np.iscomplexobj(reference) or np.iscomplexobj(observed):
        raise ValueError("metrics require real tensors")
    reference, observed = (np.asarray(x, dtype=np.float64) for x in (reference, observed))
    if reference.shape != observed.shape or not reference.size:
        raise ValueError("metrics require nonempty tensors with matching shapes")
    if not (np.isfinite(reference).all() and np.isfinite(observed).all()):
        raise ValueError("metrics require finite tensors")
    scale = max(np.max(np.abs(reference)), np.max(np.abs(observed)))
    if scale == 0:
        return ErrorMetrics(0.0, 0.0, 0.0, float("inf"), float("inf"))

    def rms(values):
        peak = np.max(np.abs(values))
        return float(peak * np.sqrt(np.mean(np.square(values / peak)))) if peak else 0.0

    with np.errstate(over="ignore"):
        delta = observed - reference
    if np.isinf(delta).any():
        delta = observed / scale - reference / scale
        error_scale = float(scale)
    else:
        error_scale = 1.0
    peak = np.max(np.abs(delta))
    noise = rms(delta)
    signal = rms(reference)
    if not noise:
        snr = float("inf")
    elif not signal:
        snr = -float("inf")
    else:
        snr = float(20 * (np.log10(signal) - np.log10(noise) - np.log10(error_scale)))
    mae = float(peak * np.mean(np.abs(delta) / peak)) if peak else 0.0
    return ErrorMetrics(mae * error_scale, noise * error_scale, float(peak) * error_scale, snr, snr)
