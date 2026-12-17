"""Composable float reference and fixed-point inference layers."""

from dataclasses import dataclass

import numpy as np

from .fxp import FxpFormat


@dataclass(frozen=True)
class InferenceFormats:
    activation: FxpFormat
    weight: FxpFormat
    state: FxpFormat
    decay: FxpFormat


def _store_array(codes, frac, fmt):
    return np.fromiter(
        (fmt.store(code, frac) for code in codes.flat), dtype=np.int64, count=codes.size
    ).reshape(codes.shape)


def _affine(inputs, weights, bias, formats):
    if formats is None:
        return inputs @ weights.T + bias
    activation, weight = formats.activation, formats.weight
    frac = activation.frac + weight.frac
    codes = activation.encode(inputs).astype(object) @ weight.encode(weights).astype(object).T
    # A bias uses the activation format, then aligns to the product grid.
    codes += bias_codes(bias, activation, weight.frac)
    return activation.decode(_store_array(codes, frac, activation))


def bias_codes(bias, fmt, shift):
    return fmt.encode(bias).astype(object) * (1 << shift)


@dataclass(frozen=True)
class Linear:
    """Weights are (out_features, in_features). Inputs may have leading axes."""

    weight: np.ndarray
    bias: np.ndarray | float = 0.0

    def __call__(self, inputs, formats=None):
        return _affine(np.asarray(inputs, dtype=float), np.asarray(self.weight, dtype=float),
                       self.bias, formats)


@dataclass(frozen=True)
class Conv1D:
    """Cross-correlation over (..., time, channels) with symmetric zero padding."""

    weight: np.ndarray
    bias: np.ndarray | float = 0.0
    stride: int = 1
    padding: int = 0

    def __call__(self, inputs, formats=None):
        inputs, weight = (np.asarray(x, dtype=float) for x in (inputs, self.weight))
        if inputs.ndim < 2 or weight.ndim != 3 or inputs.shape[-1] != weight.shape[-1]:
            raise ValueError("expected inputs (..., time, channels) and weights (out, kernel, channels)")
        if self.stride < 1 or self.padding < 0:
            raise ValueError("stride must be positive and padding nonnegative")
        outputs, kernel, channels = weight.shape
        pad = [(0, 0)] * inputs.ndim
        pad[-2] = (self.padding, self.padding)
        padded = np.pad(inputs, pad)
        if not 1 <= kernel <= padded.shape[-2]:
            raise ValueError("kernel must fit the padded input")
        windows = np.lib.stride_tricks.sliding_window_view(padded, kernel, axis=-2)
        windows = windows[..., ::self.stride, :, :].swapaxes(-1, -2)
        return _affine(windows.reshape(*windows.shape[:-2], kernel * channels),
                       weight.reshape(outputs, kernel * channels), self.bias, formats)


@dataclass(frozen=True)
class LIF:
    """Leaky integrate-and-fire over (..., time, features), with a hard reset to zero."""

    decay: float
    threshold: float = 1.0

    def __call__(self, inputs, formats=None):
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim < 2 or not 0 <= self.decay <= 1 or not 0 < self.threshold < np.inf:
            raise ValueError("LIF requires a time and feature axis, decay in [0, 1], and positive threshold")
        time_first = np.moveaxis(inputs, -2, 0)
        shape = time_first.shape[1:]
        spikes = np.empty_like(time_first, dtype=np.uint8)
        if formats is None:
            state = np.zeros(shape)
            for index, current in enumerate(time_first):
                state = self.decay * state + current
                fired = state >= self.threshold
                spikes[index] = fired
                state = np.where(fired, 0.0, state)
        else:
            state_fmt, activation, decay_fmt = formats.state, formats.activation, formats.decay
            decay = int(decay_fmt.encode(self.decay))
            threshold = int(state_fmt.encode(self.threshold))
            if threshold <= 0:
                raise ValueError("LIF threshold must encode to a positive state code")
            state = np.zeros(shape, dtype=np.int64)
            product_frac = state_fmt.frac + decay_fmt.frac
            frac = max(product_frac, activation.frac)
            currents = activation.encode(time_first).astype(object) * (1 << (frac - activation.frac))
            aligned_decay = decay * (1 << (frac - product_frac))
            for index, current in enumerate(currents):
                state = _store_array(state.astype(object) * aligned_decay + current, frac, state_fmt)
                fired = state >= threshold
                spikes[index] = fired
                state = np.where(fired, 0, state)
        return np.moveaxis(spikes, 0, -2)


@dataclass(frozen=True)
class Sequential:
    layers: tuple

    def __call__(self, inputs, formats=None):
        for layer in self.layers:
            inputs = layer(inputs, formats)
        return inputs
