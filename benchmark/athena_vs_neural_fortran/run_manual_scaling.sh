#!/bin/sh
# Build and run the batch-1 manual-loop dense scaling benchmarks.
set -e
cd "$(dirname "$0")"
# Both libraries run single-threaded so the comparison is reproducible.
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS
FLAGS='--profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"'

echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
eval fpm run benchmark_manual_scaling_athena $FLAGS
eval fpm run benchmark_manual_scaling_neural_fortran $FLAGS
