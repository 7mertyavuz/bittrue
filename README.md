# bittrue

**Bit-accurate fixed-point simulation, Pareto quantization sweep, and header-only C++17 math kernels for Edge AI, TinyML, and FPGA deployment.**

[![CI](https://github.com/7mertyavuz/bittrue/actions/workflows/ci.yml/badge.svg)](https://github.com/7mertyavuz/bittrue/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-306998)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Use bittrue to see where rounding and saturation change a model's output, sweep
activation, weight, and state formats, and check fixed-point primitives against a
C++17 implementation. NumPy is the only Python runtime dependency.

```mermaid
flowchart LR
    A["Inputs and model"] --> B["Float reference"]
    A --> C["Fixed-point inference"]
    F["Candidate formats"] --> C
    B --> D["Error and cost"]
    C --> D
    D --> E["Pareto frontier and SVG"]
```

## Install

```sh
python -m pip install .
```

## Quantize and sweep

```console
$ bittrue quantize --bits 4 --frac 2 '[-1.125,0.125,3]'
{"codes": [-5, 1, 7], "values": [-1.25, 0.25, 1.75]}

$ bittrue sweep --widths 4,8 --svg pareto.svg
act  weight  cost       rmse  pareto
  4       4    24   0.160738  yes
  8       4    32   0.061444  yes
  4       8    40   0.160141  -
  8       8    48   0.007488  yes

$ bittrue parity-cpp
Python/C++ parity passed (4064 vectors)
```

Pass `--linear-npz model.npz` to sweep your own affine layer. Include `inputs` with
shape `(..., in_features)`, `weight` with shape `(out_features, in_features)`, and
optionally a scalar or per-output `bias`. The CLI sweeps every activation and
weight width pair with two nonfractional bits per format, including the sign.
Cost counts the weight tensor plus the input and output activation vectors for
one sample, in bits. The frontier minimizes cost and RMSE. Equal-cost,
equal-error candidates are all retained.

## Python inference

```python
from bittrue import FxpFormat
from bittrue.inference import InferenceFormats, Linear
from bittrue.metrics import measure

layer = Linear([[0.37, -0.71]], bias=[0.13])
inputs = [[0.83, -0.62], [-0.27, 0.93]]
formats = InferenceFormats(
    activation=FxpFormat(8, 6),
    weight=FxpFormat(6, 4),
    state=FxpFormat(12, 8),
    decay=FxpFormat(8, 8, signed=False),
)
reference = layer(inputs)
observed = layer(inputs, formats)
print(formats.activation.encode(observed))
print(measure(reference, observed))
```

| API | Behavior |
| --- | --- |
| `FxpFormat(bits, frac, signed, rounding)` | 1–32 stored bits, zero point 0, `code × 2⁻ᶠʳᵃᶜ`. Rounding supports `nearest_away` (default), `nearest_even`, `toward_zero`, and `floor`. Stores saturate. |
| `Linear`, `Conv1D` | Quantize inputs and weights before multiplication. Quantize bias to the activation format, align it with the products, and round and saturate once after wide integer accumulation. Conv1D uses channel-last cross-correlation with stride and symmetric zero padding. |
| `LIF` | Zero initial state per call. At each step, store `decay × state + current` in the state format, compare against the threshold encoded in that format, emit 0 or 1, then reset fired states to zero. |
| `Sequential` | Compose layers with shared inference formats. Omit formats to run the floating-point reference. |
| `measure` | MAE, RMSE, maximum absolute error, SNR, and SQNR. SNR and SQNR use the same residual for a quantization comparison. |
| `sweep`, `pareto_frontier` | Evaluate a model callable over format candidates, with optional cost and error functions. Default cost sums the four format widths and default error is RMSE. |

Run the Conv1D → LIF example to sweep a temporal model and plot spike disagreement.

```sh
python examples/quickstart.py --svg temporal.svg
```

Python uses arbitrary-width integer accumulators. When targeting hardware,
match the documented store points and choose an accumulator width that holds
your dot products. The host model lets you isolate error introduced at those
store points.

## C++17 headers

Add `cpp/include` to your include path. The headers use the C++17 standard
library and require no vendor headers.

```cpp
#include <bittrue/ap_shim.hpp>
#include <bittrue/fixed_rsqrt.hpp>

constexpr bittrue::Format output(16, 8);
static_assert(output.store(-3, 9) == -2);
static_assert(bittrue::fixed_rsqrt(4, 0, output) == 128); // 1/sqrt(4) = 0.5
```

`Format::encode` and `Format::store` mirror Python rounding and saturation for
their shared input domain. C++ stores accept signed 64-bit accumulators.
`fixed_rsqrt` accepts a positive unsigned 32-bit code, uses an integer search,
and returns the saturated **floor** of the reciprocal square root on the
output grid. Its scale must satisfy
`0 <= input_frac` and `input_frac + 2 * output.frac() <= 63`.
The headers provide host reference behavior. Check synthesis support and
resource usage with your target toolchain.

## Verify locally

```sh
python -m pip install -e '.[test]'
make test
make parity
```

See [contributing](CONTRIBUTING.md) for development guidance and
[citation metadata](CITATION.cff) for research use.

## Türkçe özet

bittrue, uç yapay zekâ ve FPGA uygulamaları için sabit noktalı aritmetiği bit
düzeyinde benzetir. Linear, Conv1D ve LIF katmanlarında nicemleme hatasını ölçer,
maliyet ile hata arasındaki Pareto sınırını SVG olarak çizer ve Python ile C++17
sonuçlarını tamsayı kodları üzerinden karşılaştırır.
