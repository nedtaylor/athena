#!/bin/sh
# Run the PyTorch equivalent benchmarks on the CPU.
set -e
cd "$(dirname "$0")"
OUTPUT="${OUTPUT:-results/pytorch_cpu.csv}"
MNIST_DIR="${MNIST_DIR:-../../../MNIST-txt}"
mkdir -p "$(dirname "$OUTPUT")"

python3 pytorch_benchmarks.py all --device cpu --output "$OUTPUT" --data-dir "$MNIST_DIR"
