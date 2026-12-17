# Contributing

Install the package and test dependencies in a Python 3.10+ virtual environment.

```sh
python -m pip install -e '.[test]'
make test
make parity
```

Use g++ with C++17 support for the C++ tests. For arithmetic changes, describe the
rounding rule, storage boundary, and expected integer codes. Include cases for
negative ties and saturation when they apply. Changes shared by Python and C++
should exercise the parity vector protocol.

For sweep changes, specify which objectives are minimized and check both equal
objectives and strict dominance. Keep runtime dependencies limited to NumPy and
keep public headers usable with the C++17 standard library alone.
