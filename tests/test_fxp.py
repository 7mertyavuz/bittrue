import numpy as np
import pytest

from bittrue import FxpFormat
from bittrue.metrics import measure


@pytest.mark.parametrize(("rounding", "expected"), [
    ("nearest_away", [-3, -1, 1, 3]),
    ("nearest_even", [-2, 0, 0, 2]),
    ("toward_zero", [-2, 0, 0, 2]),
    ("floor", [-3, -1, 0, 2]),
])
def test_rounding_matches_integer_store(rounding, expected):
    fmt = FxpFormat(8, 0, rounding=rounding)
    assert fmt.encode([-2.5, -0.5, 0.5, 2.5]).tolist() == expected
    assert [fmt.store(code, 1) for code in (-5, -1, 1, 5)] == expected


def test_sub_half_and_saturation():
    fmt = FxpFormat(8, 0)
    assert fmt.encode([np.nextafter(0.5, 0), -1e300, 1e300]).tolist() == [0, -128, 127]
    unsigned = FxpFormat(32, 32, signed=False)
    assert unsigned.encode([-4, 0.5, 1]).tolist() == [0, 2**31, 2**32 - 1]
    assert unsigned.decode(2**31) == 0.5


def test_wide_integer_stores():
    fmt = FxpFormat(32, 0)
    assert fmt.store(-(1 << 90) - (1 << 60), 61) == -(1 << 29) - 1
    assert fmt.store(1 << 180, 0) == fmt.max_code


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, 1j])
def test_reject_nonreal_or_nonfinite(value):
    with pytest.raises(ValueError):
        FxpFormat(8, 4).encode(value)


@pytest.mark.parametrize("bits,frac", [(0, 0), (33, 0), (8, 9), (8, -1), (8, 0.5)])
def test_invalid_formats(bits, frac):
    with pytest.raises(ValueError):
        FxpFormat(bits, frac)


def test_metrics():
    metrics = measure([1, -1], [0.5, -0.5])
    assert metrics.mae == metrics.rmse == metrics.max_abs == 0.5
    assert metrics.snr_db == metrics.sqnr_db == pytest.approx(20 * np.log10(2))
    assert measure([0], [0]).sqnr_db == np.inf
    assert measure([0], [1]).snr_db == -np.inf
    assert measure([1e300], [-1e300]).rmse == 2e300
    with pytest.raises(ValueError):
        measure([1], [[1]])
