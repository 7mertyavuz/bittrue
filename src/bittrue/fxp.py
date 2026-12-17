"""Binary fixed-point formats and exact integer rescaling."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

ROUNDINGS = ("nearest_away", "nearest_even", "toward_zero", "floor")


@dataclass(frozen=True)
class FxpFormat:
    """A stored integer code represents code multiplied by 2**-frac."""

    bits: int
    frac: int
    signed: bool = True
    rounding: str = "nearest_away"

    def __post_init__(self):
        if not isinstance(self.bits, Integral) or not 1 <= self.bits <= 32:
            raise ValueError("bits must be an integer in [1, 32]")
        if not isinstance(self.frac, Integral) or not 0 <= self.frac <= self.bits:
            raise ValueError("frac must be an integer in [0, bits]")
        if self.rounding not in ROUNDINGS:
            raise ValueError(f"rounding must be one of {ROUNDINGS}")
        object.__setattr__(self, "bits", int(self.bits))
        object.__setattr__(self, "frac", int(self.frac))

    @property
    def min_code(self):
        return -(1 << (self.bits - 1)) if self.signed else 0

    @property
    def max_code(self):
        return (1 << (self.bits - int(self.signed))) - 1

    def encode(self, values):
        """Round finite real values and saturate to signed int64 storage."""
        if np.iscomplexobj(values):
            raise ValueError("fixed-point inputs must be real")
        values = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("fixed-point inputs must be finite")
        scaled = np.ldexp(np.clip(values, self.min_code * 2.0**-self.frac,
                                  self.max_code * 2.0**-self.frac), self.frac)
        if self.rounding == "nearest_away":
            magnitude = np.abs(scaled)
            whole = np.floor(magnitude)
            rounded = np.copysign(whole + (magnitude - whole >= 0.5), scaled)
        else:
            rounders = {"nearest_even": np.rint, "toward_zero": np.trunc, "floor": np.floor}
            rounded = rounders[self.rounding](scaled)
        return rounded.astype(np.int64)

    def decode(self, codes):
        """Convert integer codes to their exact binary64 representation."""
        return np.ldexp(np.asarray(codes, dtype=np.float64), -self.frac)

    def quantize(self, values):
        return self.decode(self.encode(values))

    def store(self, code: int, frac: int) -> int:
        """Rescale a wide accumulator exactly and saturate once."""
        if not isinstance(code, Integral) or not isinstance(frac, Integral) or frac < 0:
            raise ValueError("store requires an integer code and nonnegative frac")
        code, shift = int(code), int(frac) - self.frac
        if shift <= 0:
            result = code << -shift
        elif self.rounding == "floor":
            result = code >> shift
        else:
            denominator = 1 << shift
            whole, remainder = divmod(abs(code), denominator)
            half = denominator >> 1
            if self.rounding in ("nearest_away", "nearest_even"):
                if remainder > half or (
                    remainder == half and (self.rounding == "nearest_away" or whole % 2)
                ):
                    whole += 1
            result = -whole if code < 0 else whole
        return min(self.max_code, max(self.min_code, result))
