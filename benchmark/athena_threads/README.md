# athena thread-scaling benchmark

This benchmark separates three things that behave very differently under
`OMP_NUM_THREADS`:

| Workload | What it measures | Expected shape |
|---|---|---|
| `kernels` | A diffstruc-only graph: `loss = sum(squared(x*y + x))` on large arrays. | Kernel work scales; the whole iteration is limited by elementwise bandwidth and graph traversal. |
| `mnist` | Synthetic 28x28x1 convolutional training, one epoch, batch 32, SGD. | Partial scaling: threaded conv/pool/relu partials and update, with serial reverse-mode traversal remaining. |
| `pinn` | Burgers PINN, `2 -> 4 x 50 tanh -> 1`, Adam, forward-over-reverse loss. | Nearly flat: the serial multi-direction reverse traversal dominates. |

All workloads use the same explicit diffstruc context installed by
`configure_threads(0, ctx, nthreads)`. Coreutils' `get_env_int` parses
`OMP_NUM_THREADS`, athena's `configure_threads` applies it to the runtime and
installs the context, and diffstruc's `effective_threads` resolves the count
for athena's own `!$omp` loops while `team_size` does the same for diffstruc
kernels.

> [!NOTE]
> neural-fortran is not included in this benchmark yet. This is because the athena developers do not yet understand coarrays and how their parallelisation works, so have not tried to run neural-fortran in a multi-threaded scenario. The developers expect that neural-fortran would outpace athena in multi-threaded scenarios, but this has not been tested yet.

## Run

```bash
cd benchmark/athena_threads
sh run_threads.sh
```

The script:

- pins `VECLIB_MAXIMUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` to `1` (override them before running to test otherwise);
- builds with `fpm build --profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"`;
- runs each workload once per thread count with `OMP_NUM_THREADS`;
- writes `results/threads.csv` and raw output to `results/threads_raw.log`;
- prints ms, speedup versus one thread and the cumulative target (1.5x at 2,
  2.25x at 4, 3.375x at 8), with `MISS` when the target is not met;
- prints a separate per-doubling table for each adjacent step
  (`1->2`, `2->4`, `4->8`) using the actual ratio
  `seconds(previous)/seconds(current)`, each marked against 1.5x.

Useful overrides:

```bash
THREADS="1 2 4 8" \
WORKLOADS="kernels mnist pinn" \
REPS=5 \
MNIST_SAMPLES=4096 \
PINN_N_F=8192 \
PINN_EPOCHS=10 \
TOL=1e-5 \
sh run_threads.sh
```

To leave BLAS free to thread:

```bash
VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
sh run_threads.sh
```

## Direct application runs

```bash
fpm build --profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"
BIN=$(ls -td build/gfortran_*/app/benchmark_athena_threads | head -n 1)

OMP_NUM_THREADS=8 "$BIN" \
  --workload=kernels --n=8192 --samples=1024 --reps=5

OMP_NUM_THREADS=8 "$BIN" --workload=mnist --samples=4096

OMP_NUM_THREADS=8 "$BIN" --workload=pinn --n-f=8192 --epochs=10
```

Add `--output=results/threads.csv` to append CSV rows. The CSV columns are
`benchmark,threads,seconds,checksum,params,samples,batch,steps`.

The application fails early when built without `-fopenmp`; this benchmark is
specifically for thread scaling.

### Kernel workload details

`--n` and `--samples` default to `4096` and `1024`; the sweep uses the portable
8M-element case `8192 x 1024`. Each iteration builds `x*y + x`, squares it,
sums it, runs `grad_reverse` with `reset_graph=.true.`, reads a checksum from
`x%grad`, and tears the graph down. The program also prints the forward, sum,
reverse and teardown medians, which show where the scaling goes.

### Application workload details

`mnist` uses deterministic synthetic data (`random_setup(42)`, fixed labels),
SGD with learning rate `0.01`, batch `32`, and one epoch. `pinn` uses
`N_f=8192`, `N_0=N_b=200`, Adam (`1e-3`) and the same forward-over-reverse loss
as `example/pinn_burgers`. Both report `network%loss_val` or the final manual
loss as the checksum, so the values can be compared across thread counts.

## Measured results

Apple M-series, gfortran (OpenMP), BLAS = Apple Accelerate pinned to one thread,
`THREADS="1 2 4 8"`, `MNIST_SAMPLES=4096`, `PINN_N_F=8192`, `PINN_EPOCHS=10`:

| workload | 1 thread | 2 | 4 | 8 | speedup at 8 |
|---|---:|---:|---:|---:|---:|
| `kernels` (whole iteration) | 16 ms | 11 ms | 11 ms | 8 ms | 2.00x |
| `mnist` | 0.760 s | 0.575 s | 0.429 s | 0.398 s | 1.91x |
| `pinn` | 0.451 s | 0.417 s | 0.436 s | 0.415 s | ~1.09x |

Kernel phases for the same run:

| threads | forward | sum | reverse | teardown |
|---:|---:|---:|---:|---:|
| 1 | 6 ms | 2 ms | 8 ms | 0 ms |
| 2 | 4 ms | 1 ms | 6 ms | 0 ms |
| 4 | 4 ms | 1 ms | 6 ms | 0 ms |
| 8 | 3 ms | 0 ms | 4 ms | 0 ms |

At the portable 8M-element size the whole kernel graph scales 2.00x. The phase
medians are only a few milliseconds and the sum phase reaches the millisecond
timer floor at 8 threads, so use a larger direct-run `--n`/`--samples` if you
need a clean phase curve. The adjacent per-doubling ratios are:

| workload | step | ratio | target | result |
|---|---|---:|---:|---|
| `kernels` | 1->2 | 1.45x | 1.50x | MISS |
| `kernels` | 2->4 | 1.00x | 1.50x | MISS |
| `kernels` | 4->8 | 1.38x | 1.50x | MISS |
| `mnist` | 1->2 | 1.32x | 1.50x | MISS |
| `mnist` | 2->4 | 1.34x | 1.50x | MISS |
| `mnist` | 4->8 | 1.08x | 1.50x | MISS |
| `pinn` | 1->2 | 1.08x | 1.50x | MISS |
| `pinn` | 2->4 | 0.96x | 1.50x | MISS |
| `pinn` | 4->8 | 1.05x | 1.50x | MISS |

The cumulative 1.5x/2.25x/3.375x targets are likewise not met by the whole
graph at this size.

Checksums/losses agree across thread counts within the default 1e-5 relative
tolerance (1e-6 absolute for near-zero values). This run printed zero spread at
the available precision:

```text
kernels checksum 2.077271223E+00
mnist   loss     2.328880310E+00
pinn    loss     4.473246336E-01
```

`run_threads.sh` prints the absolute and relative spread and marks each workload
`OK` or `FAIL`; it exits non-zero when a checksum spread exceeds `TOL`.

## Why MNIST scales and PINN does not

Athena now threads the sample-local conv/pool/relu backward partials and the
disjoint `network%update` segments. MNIST reaches 1.91x in this benchmark; the
full example is lower because its 10,000-sample validation pass runs one sample
at a time and remains serial.

PINN remains around 1.09x. Sampling showed its main thread in
`loss_func -> grad_forward_multi -> forward_over_reverse_multi`: the serial
diffstruc forward-over-reverse traversal dominates, and PINN has only 7,851
parameters so the newly threaded update is negligible. The remaining serial
component is in diffstruc, which this change does not modify.

BLAS is Apple Accelerate; setting `VECLIB_MAXIMUM_THREADS`,
`OPENBLAS_NUM_THREADS` or `MKL_NUM_THREADS` to 1 or 8 made no measurable
difference. `SGEMM` frames were a few percent of the samples.

So the remaining application ceiling is the serial diffstruc reverse-mode
traversal, not BLAS or the conv sample loop. The threaded athena partials and
update take MNIST to 1.91x; PINN stays near 1.09x because its serial
forward-over-reverse traversal dominates.

## Running the real examples

Build the library once with OpenMP into the dedicated directory:

```bash
cd example/mnist
make lib-openmp
make optim mp
cd ../..
OMP_NUM_THREADS=8 ./example/mnist/bin/mnist
```

`make optomp` is a shortcut for `make lib-openmp` followed by `make optim mp`.

MNIST reads `example/mnist/test_job.in`, which sets `num_threads = 8`.
`OMP_NUM_THREADS` overrides that value. The example must run from the repository
root because its configuration path is `example/mnist/test_job.in`.

```bash
cd example/pinn_burgers
make lib-openmp
make optim mp
cd ../..
OMP_NUM_THREADS=8 PINN_N_F=8192 PINN_EPOCHS=10 \
  ./example/pinn_burgers/bin/pinn_burgers
```

`PINN_N_F`, `PINN_N_0`, `PINN_N_B` and `PINN_EPOCHS` are environment overrides
(defaults 1000, 200, 200 and 100). Use `PINN_N_F=8192` or larger to reduce the
serial fraction; measurable PINN scaling needs the dominant reductions above
diffstruc's 262144-element threshold, e.g. `PINN_N_F=262144`.

The fpm route uses the same dedicated build directory:

```bash
OMP_NUM_THREADS=8 fpm run --example mnist --profile release \
  --flag "-O3 -fopenmp" --link-flag "-fopenmp" --build-dir build/openmp

OMP_NUM_THREADS=8 PINN_N_F=8192 PINN_EPOCHS=10 \
  fpm run --example pinn_burgers --profile release \
  --flag "-O3 -fopenmp" --link-flag "-fopenmp" --build-dir build/openmp
```

## Getting application-level scaling

Athena's sample-local conv/pool/relu partials and `network%update` are now
threaded. The next step is threading diffstruc's reverse traversal
(`forward_over_reverse_multi` for PINN), which is outside athena and remains
the limiting serial component. Expect MNIST near 2x and PINN around 1.09x
until that changes.
