#!/bin/sh
# Build and run the fully connected Athena and neural-fortran benchmarks.
set -e
cd "$(dirname "$0")"
MNIST_DIR=${MNIST_DIR:-../../../MNIST-txt}
# Both libraries run single-threaded so the comparison is reproducible.
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS
FLAGS='--profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"'

echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
eval fpm run benchmark_dense_scaling_athena $FLAGS
eval fpm run benchmark_dense_scaling_neural_fortran $FLAGS

if [ -f "$MNIST_DIR/MNIST_train.txt" ]; then
   echo "MNIST data: $MNIST_DIR"
   eval fpm run benchmark_dense_mnist_athena $FLAGS -- "'$MNIST_DIR'"
   eval fpm run benchmark_dense_mnist_neural_fortran $FLAGS -- "'$MNIST_DIR'"
else
   echo "MNIST data not found at $MNIST_DIR/MNIST_train.txt; skipping dense MNIST benchmarks"
fi
