"""Compile the portable C++ testbench and compare against Python integer oracles."""

from itertools import product
from math import isqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .fxp import FxpFormat, ROUNDINGS


def _vectors():
    rng = np.random.default_rng(42)
    for bits, frac, signed, rounding in product((1, 8, 16, 32), (0, 1), (False, True), ROUNDINGS):
        frac = bits if frac else 0
        fmt = FxpFormat(bits, frac, signed, rounding)
        fields = f"{bits} {frac} {int(signed)} {ROUNDINGS.index(rounding)}"
        step = 2.0**-frac
        values = [0.0, -1e30, 1e30]
        values.extend(
            neighbor * step
            for tie in (-2.5, -0.5, 0.5, 2.5)
            for neighbor in (np.nextafter(tie, -np.inf), tie, np.nextafter(tie, np.inf))
        )
        values.extend(rng.uniform(-3, 3, size=12))
        for value, code in zip(values, fmt.encode(values)):
            yield f"q {fields} {float(value):.17g}", int(code)
        for code, source_frac in product((-(1 << 63), -5, -1, 0, 1, 5, (1 << 63) - 1),
                                         (0, frac + 1, frac + 63, frac + 64, frac + 65)):
            yield f"s {fields} {code} {source_frac}", fmt.store(code, source_frac)

    for frac, source_frac, code in product((0, 8, 16, 24), (0, 6, 15),
                                           (1, 2, 3, 4, 15, 16, 17, 2**32 - 1)):
        expected = min(2**31 - 1, isqrt((1 << (source_frac + 2 * frac)) // code))
        yield f"r 32 {frac} 1 0 {code} {source_frac}", expected


def run_cpp_parity(compiler="g++"):
    source = Path(__file__).resolve().parents[2] / "cpp"
    candidates = (source, Path(sys.prefix) / "share/bittrue",
                  Path(sys.base_prefix) / "share/bittrue",
                  Path(sys.executable).parent.parent / "share/bittrue",
                  Path.home() / ".local/share/bittrue")
    for root in candidates:
        testbench = root / "tests/parity.cpp"
        if testbench.is_file():
            break
    else:
        raise FileNotFoundError("could not locate the bittrue C++ testbench")

    vectors = list(_vectors())
    with TemporaryDirectory(prefix="bittrue-") as directory:
        executable = Path(directory) / "parity"
        subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra",
                        "-I", str(root / "include"), str(testbench), "-o", str(executable)],
                       check=True)
        result = subprocess.run([str(executable), "--vectors"], check=True, text=True,
                                input="\n".join(vector for vector, _ in vectors) + "\n",
                                capture_output=True)
    actual = result.stdout.splitlines()
    if len(actual) != len(vectors):
        raise ValueError(f"C++ parity returned {len(actual)} codes for {len(vectors)} vectors")
    for (vector, expected), code in zip(vectors, actual):
        if int(code) != expected:
            raise ValueError(f"C++ parity mismatch for {vector}: expected {expected}, got {code}")
    return len(vectors)
