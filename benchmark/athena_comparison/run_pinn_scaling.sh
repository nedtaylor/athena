#!/bin/sh
# Build and run the Burgers PINN scaling benchmark.
#
# neural-fortran has no PINN implementation, so only the athena app is run.
set -e
cd "$(dirname "$0")"
# Single-threaded so the comparison is reproducible.
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OMP_NUM_THREADS
FLAGS='--profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"'
# Optional CSV destination for the Fortran benchmark.
OUTPUT=${OUTPUT:-}

if [ -n "$OUTPUT" ]; then
   mkdir -p "$(dirname "$OUTPUT")"
   OUTPUT_ARG="--output='$OUTPUT'"
else
   OUTPUT_ARG=
fi

echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
eval fpm run benchmark_pinn_scaling_athena $FLAGS -- $OUTPUT_ARG
