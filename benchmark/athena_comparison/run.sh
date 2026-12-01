#!/bin/sh
# Build and run the matched Athena and neural-fortran benchmarks.
set -e
cd "$(dirname "$0")"
MNIST_DIR=${MNIST_DIR:-../../../MNIST-txt}
# Both libraries run single-threaded so the comparison is reproducible.
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS
# Optional CSV destination for the Fortran benchmarks.
OUTPUT=${OUTPUT:-}
FLAGS='--profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"'

if [ -n "$OUTPUT" ]; then
   mkdir -p "$(dirname "$OUTPUT")"
   OUTPUT_ARG="--output='$OUTPUT'"
else
   OUTPUT_ARG=
fi

echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
eval fpm run benchmark_simple_athena $FLAGS -- $OUTPUT_ARG
eval fpm run benchmark_simple_neural_fortran $FLAGS -- $OUTPUT_ARG
eval fpm run benchmark_sine_athena $FLAGS -- $OUTPUT_ARG
eval fpm run benchmark_sine_neural_fortran $FLAGS -- $OUTPUT_ARG

if [ -f "$MNIST_DIR/MNIST_train.txt" ]; then
   echo "MNIST data: $MNIST_DIR"
   eval fpm run benchmark_athena $FLAGS -- "'$MNIST_DIR'" $OUTPUT_ARG
   eval fpm run benchmark_neural_fortran $FLAGS -- "'$MNIST_DIR'" $OUTPUT_ARG
else
   echo "MNIST data not found at $MNIST_DIR/MNIST_train.txt; skipping MNIST benchmarks"
fi
