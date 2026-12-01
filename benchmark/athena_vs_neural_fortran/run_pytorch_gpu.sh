#!/bin/sh
# Run the PyTorch equivalent benchmarks on a GPU/MPS device.
set -e
cd "$(dirname "$0")"
DEVICE="${DEVICE:-auto}"
OUTPUT="${OUTPUT:-results/pytorch_${DEVICE}.csv}"
MNIST_DIR="${MNIST_DIR:-../../../MNIST-txt}"
mkdir -p "$(dirname "$OUTPUT")"

python3 pytorch_benchmarks.py all --device "$DEVICE" --output "$OUTPUT" --data-dir "$MNIST_DIR"
