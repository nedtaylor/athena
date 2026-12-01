#!/bin/sh
# Build and run the batch-1 manual-loop dense scaling benchmarks.
set -e
cd "$(dirname "$0")"
# Both libraries run single-threaded so the comparison is reproducible.
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS
FLAGS='--profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"'
# Optional CSV destination for the Fortran benchmarks.
OUTPUT=${OUTPUT:-}

if [ -n "$OUTPUT" ]; then
   mkdir -p "$(dirname "$OUTPUT")"
   OUTPUT_ARG="--output='$OUTPUT'"
else
   OUTPUT_ARG=
fi

echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
eval fpm run benchmark_manual_scaling_athena $FLAGS -- $OUTPUT_ARG
eval fpm run benchmark_manual_scaling_neural_fortran $FLAGS -- $OUTPUT_ARG
