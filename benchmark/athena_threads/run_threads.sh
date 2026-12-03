#!/bin/sh
# Thread-scaling sweep for benchmark_athena_threads.
set -eu

cd "$(dirname "$0")"

THREADS=${THREADS:-"1 2 4 8"}
WORKLOADS=${WORKLOADS:-"kernels mnist pinn"}
REPS=${REPS:-5}
MNIST_SAMPLES=${MNIST_SAMPLES:-4096}
PINN_N_F=${PINN_N_F:-8192}
PINN_EPOCHS=${PINN_EPOCHS:-10}
OUT=${OUT:-results/threads.csv}
RAW=${RAW:-results/threads_raw.log}
TOL=${TOL:-1e-5}

# Isolate OpenMP by default. Apple Accelerate, OpenBLAS and MKL honour these
# variables before their thread pools are created.
: "${VECLIB_MAXIMUM_THREADS:=1}"
: "${OPENBLAS_NUM_THREADS:=1}"
: "${MKL_NUM_THREADS:=1}"
export VECLIB_MAXIMUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS

mkdir -p "$(dirname "$OUT")" "$(dirname "$RAW")"
: > "$OUT"
: > "$RAW"

echo "OpenMP thread sweep" | tee -a "$RAW"
echo "BLAS pinned: VECLIB_MAXIMUM_THREADS=$VECLIB_MAXIMUM_THREADS" \
     "OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS" \
     "MKL_NUM_THREADS=$MKL_NUM_THREADS" | tee -a "$RAW"

fpm build --profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp" \
    > "$RAW" 2>&1 || { cat "$RAW"; exit 1; }

BIN=$(ls -td build/gfortran_*/app/benchmark_athena_threads 2>/dev/null | head -n 1)
if [ -z "${BIN:-}" ]; then
   echo "could not find benchmark_athena_threads binary" >&2
   exit 1
fi
echo "binary: $BIN" | tee -a "$RAW"

for w in $WORKLOADS; do
   case "$w" in
      kernels) W_ARGS="--n=8192 --samples=1024" ;;
      mnist)   W_ARGS="--samples=$MNIST_SAMPLES" ;;
      pinn)    W_ARGS="--n-f=$PINN_N_F --epochs=$PINN_EPOCHS" ;;
      all)     W_ARGS="--samples=$MNIST_SAMPLES --n-f=$PINN_N_F --epochs=$PINN_EPOCHS" ;;
      *)       echo "unknown workload: $w" >&2; exit 1 ;;
   esac
   for t in $THREADS; do
      echo "=== workload=$w threads=$t ===" | tee -a "$RAW"
      OMP_NUM_THREADS="$t" "$BIN" --workload="$w" --reps="$REPS" \
          $W_ARGS --output="$OUT" | tee -a "$RAW"
   done
done

echo "" | tee -a "$RAW"
echo "thread scaling (ms, speedup vs 1 thread, cumulative target)" | tee -a "$RAW"
printf '%-8s %7s %10s %8s %8s %6s %14s\n' \
    workload threads ms speedup target status checksum | tee -a "$RAW"

python3 - "$OUT" "$TOL" <<'PY'
import csv
import math
import sys

path = sys.argv[1]
tol = float(sys.argv[2])
with open(path, newline="") as handle:
    rows = list(csv.DictReader(handle))

by = {}
for row in rows:
    by.setdefault(row["benchmark"], {})[int(row["threads"])] = row

for name in ("kernels", "mnist", "pinn"):
    if name not in by:
        continue
    data = by[name]
    base = float(data[1]["seconds"]) if 1 in data else None
    for threads in sorted(data):
        row = data[threads]
        seconds = float(row["seconds"])
        checksum = float(row["checksum"])
        if base is not None and base > 0.0:
            speedup = base / seconds
            target = 1.5 ** math.log2(threads)
            status = "OK" if speedup + 1.0e-9 >= target else "MISS"
            sp_text = f"{speedup:8.2f}"
            tg_text = f"{target:8.2f}"
        else:
            sp_text = f"{'n/a':>8s}"
            tg_text = f"{'n/a':>8s}"
            status = "n/a"
        print(f"{name:8s} {threads:7d} {seconds*1000.0:10.3f} "
              f"{sp_text} {tg_text} {status:6s} {checksum:14.6e}")

print()
print("per-doubling ratio (adjacent seconds(previous)/seconds(current), target 1.50x)")
print(f"{'workload':8s} {'step':>8s} {'prev_ms':10s} {'curr_ms':10s} "
      f"{'ratio':8s} {'target':8s} {'status':6s}")
for name in ("kernels", "mnist", "pinn"):
    if name not in by:
        continue
    threads = sorted(by[name])
    for prev, curr in zip(threads, threads[1:]):
        prev_s = float(by[name][prev]["seconds"])
        curr_s = float(by[name][curr]["seconds"])
        ratio = prev_s / curr_s if curr_s > 0.0 else float("nan")
        status = "OK" if ratio + 1.0e-9 >= 1.5 else "MISS"
        print(f"{name:8s} {f'{prev}->{curr}':>8s} {prev_s*1000.0:10.3f} "
              f"{curr_s*1000.0:10.3f} {ratio:8.2f} {1.50:8.2f} {status:6s}")

print()
print(f"checksum tolerance: relative {tol:.1e} (absolute 1e-6 for near zero)")
failed = False
for name in ("kernels", "mnist", "pinn"):
    if name not in by:
        continue
    values = [float(r["checksum"]) for r in by[name].values()]
    spread = max(values) - min(values)
    scale = max(1.0e-12, abs(sum(values) / len(values)))
    rel_spread = spread / scale
    status = "OK" if rel_spread <= tol or spread <= 1.0e-6 else "FAIL"
    if status == "FAIL":
        failed = True
    print(f"checksum {name}: min={min(values):.9e} max={max(values):.9e} "
          f"abs_spread={spread:.3e} rel_spread={rel_spread:.3e} {status}")
sys.exit(1 if failed else 0)
PY
