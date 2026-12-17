import numpy as np

from bittrue import FxpFormat
from bittrue.inference import Conv1D, InferenceFormats, LIF, Linear, Sequential


FORMATS = InferenceFormats(FxpFormat(8, 4), FxpFormat(8, 4),
                           FxpFormat(8, 4), FxpFormat(8, 8, False))


def test_linear_batch_and_bias():
    layer = Linear([[0.5, -0.25], [0.25, 1]], [0.125, -0.125])
    inputs = [[2, 1], [0, 2]]
    expected = [[0.875, 1.375], [-0.375, 1.875]]
    np.testing.assert_array_equal(layer(inputs), expected)
    np.testing.assert_array_equal(layer(inputs, FORMATS), expected)


def test_products_cancel_beyond_signed_int64():
    unsigned = FxpFormat(32, 0, False)
    signed = FxpFormat(32, 0)
    formats = InferenceFormats(unsigned, signed, signed, signed)
    maximum = 2**32 - 1
    weights = [2**31 - 1] * 3 + [-(2**31 - 1)] * 3
    layer = Linear([weights], bias=[1])
    np.testing.assert_array_equal(layer([maximum] * 6, formats), [1])


def test_conv_stride_padding_and_channel_order():
    conv = Conv1D([[[1, 2], [3, 4]]], stride=2, padding=1)
    inputs = [[[1, 0], [0, 1], [1, 1]]]
    expected = [[[3], [9]]]
    np.testing.assert_array_equal(conv(inputs), expected)
    np.testing.assert_array_equal(conv(inputs, FORMATS), [[[3], [7.9375]]])


def test_lif_recurrence_reset_and_composition():
    model = Sequential((Linear([[1]]), LIF(decay=0.5)))
    inputs = [[[0.75], [0.625], [0.75], [0.25]]]
    expected = [[[0], [1], [0], [0]]]
    np.testing.assert_array_equal(model(inputs), expected)
    np.testing.assert_array_equal(model(inputs, FORMATS), expected)


def test_lif_accumulates_before_rounding_at_the_state_store():
    formats = InferenceFormats(FxpFormat(8, 4), FxpFormat(8, 4),
                               FxpFormat(8, 1), FxpFormat(8, 7, False))
    np.testing.assert_array_equal(LIF(0.5, 1)([[0.5], [0.6875], [0.25]], formats),
                                  [[0], [1], [0]])
