PYTHON ?= python3
CXX ?= g++

.PHONY: test test-python test-cpp parity demo

test: test-python test-cpp

test-python:
	PYTHONPATH=src "$(PYTHON)" -m pytest tests/ -v

build/parity: cpp/tests/parity.cpp $(wildcard cpp/include/bittrue/*.hpp)
	mkdir -p build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I cpp/include $< -o $@

test-cpp: build/parity
	./build/parity

parity:
	PYTHONPATH=src "$(PYTHON)" -m bittrue.cli parity-cpp --compiler "$(CXX)"

demo:
	PYTHONPATH=src "$(PYTHON)" examples/quickstart.py
