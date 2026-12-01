# Athena vs neural-fortran benchmarks

Matched timing comparisons between Athena and neural-fortran. The dense pairs
use identical architectures, data and optimiser-step counts, with learning
rates chosen to match effective gradients. The original convolutional MNIST
pair is the documented exception: Athena runs 1,563 ceil-based batches against
neural-fortran's 1,562, at the same nominal learning rate of 0.01. Timing covers
the training call; app-level construction, data loading and final evaluation are
excluded, but Athena's in-`train` input/output copy remains inside the timed
call (see the dense sections).

## MNIST

One-epoch timing benchmark on identical data and architecture.

- Data: the same plain-text MNIST files used by the Athena example
  (`MNIST_train.txt`, `MNIST_test.txt`), first 50,000 rows for training,
  10,000 test rows, pixels scaled to [0,1].
- Architecture: `conv2d(32, 3x3, relu, valid)` -> `maxpool2d(2,2)` ->
  `dense(100, relu)` -> `dense(10, softmax)`.
- Training: MSE loss, SGD without momentum, learning rate 0.01, batch 32,
  one epoch (Athena runs 1,563 ceil-based batches, the last with 16 rows;
  neural-fortran runs 1,562 floor-based batches), fixed seed.
- Timing: wall clock around the single `train` call; app-level data loading and
  the final test pass are excluded (see the dense sections for the in-`train`
  copy caveat).

## Fully connected MNIST

A dense-only counterpart to the convolutional MNIST benchmark, so the two
libraries can be compared without convolution or pooling kernels.

- Data: the same plain-text MNIST files, but the first 49,984 training rows
  (not 50,000) and all 10,000 test rows. 49,984 = 1,562 * 32, so Athena's
  ceil-based batching and neural-fortran's floor-based batching both take
  exactly 1,562 optimiser steps. Pixels are scaled to [0,1] by `mnist_data`;
  Athena uses one-hot targets and neural-fortran uses `label_digits`.
- Architecture: `input(784)` -> `dense(100, relu)` -> `dense(10, softmax)`,
  identical in both apps. The parameter count is 79,510
  ((784 + 1) * 100 + (100 + 1) * 10), checked with each library's
  `get_num_params()`; the apps `error stop` on a mismatch.
- Training: MSE loss, SGD without momentum, batch 32, one epoch, fixed seed
  (all elements of the `random_seed` array set to 42 immediately before network
  construction). Athena uses `shuffle_batches=.true.` and
  `early_stopping=.false.` to guarantee no early termination. The convergence
  check runs after each epoch, so it is inert for this one-epoch MNIST run but
  required for the multi-epoch scaling runs.
- Optimiser matching: Athena's MSE is the mean over `batch * 10` elements
  divided by 2, so its gradient scale is `(1/(10B)) * sum(error)`.
  neural-fortran's `mse` derivative is `2 * error / 10` per sample and its
  `update` divides accumulated gradients by the batch size, giving
  `(2/(10B)) * sum(error)`. Athena learning rate 1.0 against neural-fortran 0.5
  therefore produces identical updates. Lower rates (0.02/0.01) underfit after
  one epoch (0.3188 and 0.2146 test accuracy); the chosen pair did not diverge
  in the reported run. Accuracy is from a single seed and is dominated by
  library-specific initialisation and neural-fortran's sampling with
  replacement, so it is not a library-quality comparison. In this
  neural-fortran revision dense weights are initialised as
  `N(0,1) / input_size`, which makes its first-layer activations and gradients
  very small.
- Timing: `wall_time()` (monotonic, nanosecond) around the single `train`
  call, plus `cpu_time` for CPU seconds. Athena's `train` internally copies the
  rank-2 input/output arrays and polls `STOPCAR` once per batch; both costs are
  inside the timed call, while neural-fortran indexes the caller's arrays
  directly. This biases the comparison against Athena, so its times are
  conservative. App-level data loading, construction, compilation and the final
  test pass are excluded, but the in-`train` copy is included. The
  neural-fortran test loop uses `maxloc(net%predict(x_test(:,i)))` against
  `maxloc(y_test(:,i))`, as in the convolutional benchmark.
- Output: one `RESULT` line per library with `train_s`, `cpu_s`,
  `samples_per_s` (49,984 / `train_s`), `test_acc` and `params`.

Exact command:

```sh
MNIST_DIR=/path/to/MNIST-txt ./run_dense.sh
```

or directly:

```sh
fpm run benchmark_dense_mnist_athena --profile release \
  --flag "-O3 -fopenmp" --link-flag "-fopenmp" -- /path/to/MNIST-txt
fpm run benchmark_dense_mnist_neural_fortran --profile release \
  --flag "-O3 -fopenmp" --link-flag "-fopenmp" -- /path/to/MNIST-txt
```

Limitations: accuracy is after one epoch from a single seed and is not a
convergence or library-quality comparison. The libraries use different weight
initialisation, batch sampling (Athena shuffles a full pass, neural-fortran
samples random contiguous batches with replacement) and update implementations,
so the test accuracies are indicative only. The timed work is the same number of
samples, layers, batch size and optimiser steps, subject to the in-`train` copy
caveat above.

## Fully connected scaling

Depth and width sweep on synthetic data, isolating dense-layer scaling without
external data loading. Athena's in-`train` copy and `STOPCAR` poll remain inside
the timed call, as in the dense MNIST pair.

- Data: `generate_scaling_data` in `bench_scaling` produces a 784 x 2,048
  real32 input in approximately `[-1,1]` (the top value can round to 1.0 in
  real32) from a 31-bit integer LCG
  (`state = mod(state*1103515245 + 12345, 2**31)`) and one-hot targets cycling
  through the ten classes. Both apps call the same routine, so the arrays are
  identical and compiler-independent.
- Architecture: `input(784)` -> `depth` hidden `dense(width, relu)` layers ->
  `dense(10, softmax)`, built with variable-depth loops (Athena `net%add`,
  neural-fortran allocatable `type(layer)` array).
- Parameter formula: `(depth - 1) * width**2 + (depth + 794) * width + 10`
  (bias in every dense layer). The apps compare `get_num_params()` against
  `count_params(depth, width)` and `error stop` on a mismatch.
- Training: MSE loss, SGD without momentum, batch 32. Athena makes four full
  passes over 2,048 samples; neural-fortran draws 4 x 64 random batches with
  replacement (about 2.5 effective passes). Both execute exactly 64 steps per
  epoch and 256 steps total. Athena learning rate 0.002 and neural-fortran 0.001
  (2:1 effective-gradient matching, small enough to avoid divergence in the
  deep ReLU configurations); Athena uses `early_stopping=.false.` and
  `shuffle_batches=.true.`. The scaling targets are input-independent (one-hot
  class cycling by sample index), so this is an arithmetic-throughput and
  timing benchmark, not a convergence comparison.
- Repeats and timing: every configuration is run three times with a fresh
  network, re-seeding with 42 before each construction; construction,
  compilation and optimiser setup are outside the timed region. Because the
  seed is fixed, the three repeats use identical initial weights; they measure
  timing noise, not initialisation variance. The 13-17 ms small-width timings
  are near the measurement floor and run-to-run ratios can flip, so no robust
  crossover point can be claimed. The reported `train_s` is the median of the
  three wall-clock times and `samples_per_s = 2048 * 4 / train_s`. The shared
  module provides the median-of-three helper.
- Threading: `run_dense.sh` exports `OMP_NUM_THREADS=1` by default so both
  libraries run single-threaded and the comparison is reproducible. Overriding
  it to >1 gives Athena additional threads that this neural-fortran build
  (without `PARALLEL`) cannot use, so the comparison is no longer single-thread
  matched. The published numbers use 1.
- Remaining Athena I/O: `train` still emits one epoch-summary line per epoch
  even at `verbose=0`; those writes are inside the timed region (4 per scaling
  repetition, 1 per MNIST run) and are included in the reported Athena times.

Configuration grid (depth is the number of hidden layers):

| depth | width | params |
|---|---|---|
| 2 | 1 | 807 |
| 2 | 2 | 1,606 |
| 2 | 4 | 3,210 |
| 2 | 8 | 6,442 |
| 2 | 16 | 13,002 |
| 2 | 32 | 26,506 |
| 2 | 64 | 55,050 |
| 2 | 128 | 118,282 |
| 2 | 256 | 269,322 |
| 2 | 512 | 669,706 |
| 2 | 1024 | 1,863,690 |
| 1 | 128 | 101,770 |
| 4 | 128 | 151,306 |
| 8 | 128 | 217,354 |

## Batch-size sweep

A focused extension of the dense scaling sweep that varies the `train` batch
size while holding the architecture, data, loss and optimiser fixed. It uses
each library's `net%train` at every batch size, including batch 1; this is not
the manual `forward`/`backward`/`update` loop used by the separate batch-1
section below.

- Architectures: four representative points from the main grid, covering small,
  medium, large and deep networks: `(2,16)` with 13,002 parameters, `(2,128)`
  with 118,282, `(2,1024)` with 1,863,690 and `(8,128)` with 217,354. The full
  14-point batch-32 table above is unchanged.
- Data: the same `generate_scaling_data` 784 x 2,048 real32 inputs and one-hot
  cyclic targets. Both apps use identical arrays and process the same number of
  sample presentations.
- Training: MSE, SGD without momentum, batch sizes 1, 2, 4, 8, 16 and 32. Four
  full passes over 2,048 samples = 8,192 sample presentations for every batch
  size, so the number of optimiser steps is `8,192 / batch_size` (8,192, 4,096,
  2,048, 1,024, 512 and 256 respectively). Athena uses learning rate 0.002 and
  neural-fortran 0.001, the same 2:1 effective-gradient match as the other dense
  sweeps. Athena shuffles batches; neural-fortran samples batches with
  replacement.
- Repeats and timing: three fresh-network repeats per point, seeded with 42
  before construction, median wall time. Construction, compilation, data
  generation and optimiser setup are outside the timed region; only the
  `net%train` call is timed. The neural-fortran optimizer is warmed up with a
  zero-gradient `update` before timing. `run_batch_scaling.sh` exports
  `OMP_NUM_THREADS=1` by default so both libraries run single-threaded.
  Athena still emits one epoch-summary line per epoch inside the timed call;
  that I/O is included in its times.
- Parameter counts are checked against `count_params(depth, width)` in both
  apps; every published count matches.

## Manual-loop dense scaling (batch 1)

A batch-1 counterpart to the fully connected scaling sweep. It isolates the
manual `forward`/`backward`/`update` protocol used by the simple and sine
benchmarks instead of the batched `train` call measured above, and sweeps dense
network size to find where Athena overtakes neural-fortran.

- Purpose: measure how the per-step manual training protocol scales with dense
  network size and locate the size at which Athena overtakes neural-fortran, if
  any.
- Data and order: the same `generate_scaling_data` 784 x 2,048 real32 inputs and
  one-hot targets as the batched sweep. Both apps iterate samples `i = 1..2048`
  in fixed order for one epoch with no shuffling and no random batches, so both
  libraries process exactly the same sample sequence.
- Architecture: `input(784)` -> `depth` hidden `dense(width, relu)` layers ->
  `dense(10, softmax)`, built with variable-depth loops. Parameter counts are
  checked against `count_params(depth, width)` and the apps `error stop` on a
  mismatch, as in the batched sweep.
- Configuration grid: the same 14 `configs` as the batched sweep, plus two
  larger depth-2 widths (2,048 and 4,096) held in a separate `manual_configs`
  array. The batched grid and its results are unchanged.
- Training: MSE loss, SGD without momentum, batch 1 (one optimiser step per
  sample) and 2,048 steps per repeat (`manual_epochs = 1`). Athena learning rate
  0.002 and neural-fortran 0.001, the same 2:1 effective-gradient matching as
  the batched sweep. `manual_epochs` started at 2 (4,096 steps), but at width
  1,024 that took 13.5 s per repeat for Athena, so it was reduced to 1; the
  14-point base sweep then spans about 20 ms (width 1) to about 7 s (width
  1,024) per repeat, and the two deliberately larger extension points take
  about 23 s and 84 s per Athena repeat. The full 16-point sweep takes roughly
  6-7 minutes for Athena and about 3 minutes for neural-fortran on the machine
  below, under the ~15-minute budget per library.
- Repeats and timing: three repeats per configuration with a fresh network,
  re-seeding with 42 before each construction. Construction, compilation and
  optimiser/loss setup are outside the timed region; the neural-fortran
  optimiser is additionally warmed up with a zero-gradient `update` so its
  first-call allocation is excluded. Only the manual step loop is timed with
  `wall_time()`, and the reported `train_s` is the median of the three wall
  times. Because the seed is fixed, the repeats measure timing noise, not
  initialisation variance.
- Athena manual step: `forward(x_step)`, `expected_array = y_array`,
  `loss_eval(1,1)`, `grad_reverse()`, `update()`, then `release_expression()` to
  avoid graph and memory growth. The `array_shape=[10,1]` target buffer is
  allocated once outside the loop and only its values are rewritten per step.
- neural-fortran manual step: `forward(x_step)`, `backward(y_step)`,
  `update(optimiser=optimiser)` with the default batch size of 1.
- Threading: `run_manual_scaling.sh` exports `OMP_NUM_THREADS=1` by default so
  both libraries run single-threaded and the comparison is reproducible.
- Output: one line per configuration per library with `params`, `samples`,
  `steps`, `repeats`, `train_s`, `samples_per_s = steps / train_s` and
  `us_per_step = 1e6 * train_s / steps`.

Configuration grid (depth is the number of hidden layers; the last two rows are
the manual-only extension):

| depth | width | params |
|---|---|---|
| 2 | 1 | 807 |
| 2 | 2 | 1,606 |
| 2 | 4 | 3,210 |
| 2 | 8 | 6,442 |
| 2 | 16 | 13,002 |
| 2 | 32 | 26,506 |
| 2 | 64 | 55,050 |
| 2 | 128 | 118,282 |
| 2 | 256 | 269,322 |
| 2 | 512 | 669,706 |
| 2 | 1024 | 1,863,690 |
| 1 | 128 | 101,770 |
| 4 | 128 | 151,306 |
| 8 | 128 | 217,354 |
| 2 | 2048 | 5,824,522 |
| 2 | 4096 | 20,037,642 |

Observed (latest run, `OMP_NUM_THREADS=1`, 2,048 steps, median of three):

| depth | width | params | Athena (s) | neural-fortran (s) | relative (nf / Athena) | Athena us/step | nf us/step |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 807 | 0.018980 | 0.004397 | 0.23 | 9.27 | 2.15 |
| 2 | 2 | 1,606 | 0.024492 | 0.004510 | 0.18 | 11.96 | 2.20 |
| 2 | 4 | 3,210 | 0.028067 | 0.006017 | 0.21 | 13.71 | 2.94 |
| 2 | 8 | 6,442 | 0.038830 | 0.010096 | 0.26 | 18.96 | 4.93 |
| 2 | 16 | 13,002 | 0.060863 | 0.019523 | 0.32 | 29.72 | 9.53 |
| 2 | 32 | 26,506 | 0.125309 | 0.037666 | 0.30 | 61.19 | 18.39 |
| 2 | 64 | 55,050 | 0.241264 | 0.075206 | 0.31 | 117.81 | 36.72 |
| 2 | 128 | 118,282 | 0.464201 | 0.156090 | 0.34 | 226.66 | 76.22 |
| 2 | 256 | 269,322 | 0.946611 | 0.352133 | 0.37 | 462.21 | 171.94 |
| 2 | 512 | 669,706 | 2.328028 | 0.919010 | 0.39 | 1136.73 | 448.74 |
| 2 | 1024 | 1,863,690 | 7.011346 | 2.820743 | 0.40 | 3423.51 | 1377.32 |
| 1 | 128 | 101,770 | 0.376882 | 0.132785 | 0.35 | 184.02 | 64.84 |
| 4 | 128 | 151,306 | 0.558557 | 0.199326 | 0.36 | 272.73 | 97.33 |
| 8 | 128 | 217,354 | 0.812263 | 0.289922 | 0.36 | 396.61 | 141.56 |
| 2 | 2048 | 5,824,522 | 23.002250 | 11.829964 | 0.51 | 11231.57 | 5776.35 |
| 2 | 4096 | 20,037,642 | 83.827212 | 41.096678 | 0.49 | 40931.26 | 20066.74 |

No crossover was found: neural-fortran is faster at every configuration in the
batch-1 manual protocol. The `nf / Athena` ratio rises from 0.18-0.23 at the
smallest networks to a peak of about 0.51 at width 2,048 (5.8M parameters), and
is 0.49 at width 4,096 (20.0M parameters); it never reaches 1.0, so Athena does
not overtake neural-fortran anywhere in the tested range. In relative terms the
gap narrows from neural-fortran being about 4-5.5x faster at the smallest widths
to about 2.0x faster at widths 2,048 and 4,096; it approaches a plateau rather
than crossing 1.0. The two post-fix runs agree near the largest points: widths
512, 1,024, 2,048 and 4,096 gave `nf / Athena` of 0.38, 0.39, 0.49 and 0.47 in
one run and 0.39, 0.40, 0.51 and 0.49 in the other. The intermediate widths
show more run-to-run scatter but stay well below 1.0.

Limitations: this is a batch-1 regime, not the batched `train` protocol where
Athena is faster (above). Athena builds and releases an expression graph for
every single sample; that per-step overhead, together with the `expected_array`
copy and `loss_eval` call, rather than arithmetic throughput, dominates here;
neural-fortran also applies per-sample updates but with a leaner batch-1 path.
The targets are synthetic and input-independent, so this measures arithmetic and
orchestration throughput, not convergence. Timings are single-threaded and
machine-specific, and the fixed seed means repeats measure timing noise rather
than initialisation variance. The existing simple and sine benchmarks are the
tiny-network anchors in this same protocol, and they show the same direction
(neural-fortran faster).

## Simple function

Adapted from the `simple` example in both libraries: learn
`y = [0.123456, 0.246802]` from `x = [0.2, 0.4, 0.6]`.

- Architecture: `input(3)` -> `dense(5, tanh)` -> `dense(2, sigmoid)`.
- Loss and optimiser: MSE in both apps, SGD with batch 1. Athena uses learning
  rate 2 and neural-fortran uses learning rate 1: Athena's MSE is mean/2 while
  neural-fortran's is sum/n, so the doubled Athena rate matches the effective
  gradients.
- Training: 501 iterations (`n = 0..500`), one pass, fixed seed
  (the `random_seed` array is filled with ones).
- Timing: wall clock from `wall_time()` (POSIX
  `clock_gettime(CLOCK_MONOTONIC)`, nanosecond resolution) and CPU time around
  the single pass; network construction and final evaluation are excluded.
- Metric: prediction MSE on the training sample after the single pass.

## Sine function

Adapted from the `sine` example in both libraries: approximate
`(sin(x) + 1) / 2` over `x` in `[0, 2*pi]`.

- Architecture: `input(1)` -> `dense(5, tanh)` -> `dense(1, sigmoid)`.
- Loss and optimiser: MSE in both apps, SGD with batch 1. Athena uses learning
  rate 2 and neural-fortran uses learning rate 1 for the same reason as the
  simple benchmark (mean/2 versus sum/n MSE).
- Training: each iteration draws a random `x` in `[0, 2*pi]` and sets
  `y = (sin(x) + 1) / 2`; 100,001 iterations (`n = 0..100000`), fixed seed.
  Both apps re-seed immediately before the training loop, after network
  construction, so the sampled `x` sequence is identical.
- Timing: nanosecond wall clock (`wall_time()`) around the training loop only.
- Metric: MSE on 30 evenly spaced test points
  `x = (i - 1) * 2*pi / 30`, `y = (sin(x) + 1) / 2`, after training.

## Deliberate deviations from the original examples

- The hidden layer uses tanh in both apps; neural-fortran's `dense` defaults to
  sigmoid.
- The sine benchmark uses 100,001 iterations; the Athena example uses 10,001.
- The neural-fortran SGD optimiser is constructed once outside the loop
  instead of once per iteration.
- The simple benchmark times a single 501-step pass with a nanosecond POSIX
  wall clock; no repeated passes are used.
- Athena uses learning rate 2 against neural-fortran's 1 to compensate for
  Athena's mean/2 MSE versus neural-fortran's sum/n MSE.
- Both Athena loops release the consumed loss graph each step
  (`loss%release_expression()`), as `network%train` does internally. Without
  this cleanup the manual 100,000-step sine loop accumulates expression history
  and takes roughly 151 s.

## Manual-loop memory retention

An earlier version retained the loss-root gradient record for every manual
step: `release_expression` discarded the root operands before checking whether
the root was a variable, so the root looked like a variable and its gradient
was zeroed instead of released. Releasing that gradient before discarding the
operands keeps the manual 100,001-step sine loop at about 4 MB peak RSS instead
of growing to 97 MB, and removes the cumulative slowdown (about 0.43 s instead
of 8.8 s).

## Run

```sh
MNIST_DIR=/path/to/MNIST-txt ./run.sh
```

The script runs the simple and sine pairs first, then runs the MNIST pair only
if `$MNIST_DIR/MNIST_train.txt` exists; otherwise it prints a skip message.
`MNIST_DIR` defaults to `../../../MNIST-txt` relative to this directory. The
script builds/runs the four simple/sine executables, plus the two MNIST
executables when MNIST data are present. The first run fetches neural-fortran
(the branch specified in `fpm.toml`) and builds both libraries.

For the fully connected pairs, use the separate script (the old `run.sh` and
convolutional MNIST pair are unchanged):

```sh
MNIST_DIR=/path/to/MNIST-txt ./run_dense.sh
```

`run_dense.sh` runs the dense scaling pair first, then the dense MNIST pair if
`$MNIST_DIR/MNIST_train.txt` exists. It exports `OMP_NUM_THREADS=1` by default
(override by setting it in the environment) so both libraries run
single-threaded, and uses the same release flags as `run.sh`.

For the batch-size sweep, use:

```sh
./run_batch_scaling.sh
```

`run_batch_scaling.sh` exports `OMP_NUM_THREADS=1` by default (override by
setting it in the environment) and uses the same release flags as the other
runners. It runs the 4-architecture x 6-batch-size sweep for Athena, then for
neural-fortran.

For the batch-1 manual-loop dense scaling pair, use:

```sh
./run_manual_scaling.sh
```

`run_manual_scaling.sh` exports `OMP_NUM_THREADS=1` by default (override by
setting it in the environment) and uses the same release flags as `run.sh` and
`run_dense.sh`. It runs the 16-point manual sweep for Athena, then for
neural-fortran.

To run a single benchmark directly:

```sh
fpm run benchmark_sine_athena --profile release \
  --flag "-O3 -fopenmp" --link-flag "-fopenmp"
```

## Observed (Apple M2 Pro, gfortran 15.2)

Observed with neural-fortran revision
`17d01b55582e5df19557d2d70e03211f9b1820d9` (from `build/cache.toml`).
`fpm.toml` follows the `main` branch, so results may change with upstream.

### MNIST

| library | train (s) | test accuracy | peak RSS |
|---|---|---|---|
| Athena | 5.596 | 0.7791 | 810.7 MB |
| neural-fortran | 58.10 | 0.3468 | 202 MB |

Athena's test loss for this run was 0.02079. Accuracy is after a single epoch
and is not a convergence comparison; the libraries use different
initialisation, batch sampling (Athena shuffles a full pass, neural-fortran
samples batches with replacement) and update implementations. The timing covers
the same layer shapes and batch size; Athena also processes a final 16-row batch
(1,563 batches versus neural-fortran's 1,562). Peak RSS was measured with
`/usr/bin/time -l`.

Regression controls (separate from the matched benchmarks): the Athena MNIST
example, run for one epoch, trained in 15.34 s with accuracy 0.98140, loss
0.05878 and 713 MB peak RSS; the PINN Burgers example reached loss 0.21799
after 100 epochs with no NaNs. These controls are not matched-library
comparisons.

### Fully connected MNIST

Measured with `OMP_NUM_THREADS=1`, 1,562 steps and learning rates 1.0 (Athena)
and 0.5 (neural-fortran):

| library | train wall (s) | train CPU (s) | samples/s | test accuracy |
|---|---|---|---|---|
| Athena | 0.3817 | 0.3799 | 130,968 | 0.9160 |
| neural-fortran | 1.0679 | 1.0657 | 46,806 | 0.8483 |

Athena was 2.80x faster for the same 1,562 steps and 79,510 parameters. The
neural-fortran timing now excludes first-call optimiser allocation: the
optimiser is constructed and linked with a zero-gradient `net%update` before
timing. Accuracy is from a single seed and is not a library-quality comparison:
it is dominated by library-specific initialisation and by neural-fortran
sampling batches with replacement, and neural-fortran's dense weights start at
`N(0,1) / input_size`. Lower learning rates (0.02/0.01) underfit after one
epoch in an earlier check (0.3188 Athena, 0.2146 neural-fortran); the chosen
pair did not diverge in the reported run.

### Fully connected scaling

Median of three repetitions, 256 steps per repetition, `OMP_NUM_THREADS=1`.
The full 14-point grid was kept; no epochs or widths were reduced.

| depth | width | params | Athena (s) | neural-fortran (s) | relative (nf / Athena) |
|---|---|---|---|---|---|
| 2 | 1 | 807 | 0.013215 | 0.013359 | 1.01 |
| 2 | 2 | 1,606 | 0.014779 | 0.016431 | 1.11 |
| 2 | 4 | 3,210 | 0.015814 | 0.016047 | 1.01 |
| 2 | 8 | 6,442 | 0.017291 | 0.019837 | 1.15 |
| 2 | 16 | 13,002 | 0.020738 | 0.032932 | 1.59 |
| 2 | 32 | 26,506 | 0.028273 | 0.067723 | 2.40 |
| 2 | 64 | 55,050 | 0.045854 | 0.132775 | 2.90 |
| 2 | 128 | 118,282 | 0.078337 | 0.265075 | 3.38 |
| 2 | 256 | 269,322 | 0.168816 | 0.582617 | 3.45 |
| 2 | 512 | 669,706 | 0.469258 | 1.549835 | 3.30 |
| 2 | 1024 | 1,863,690 | 1.105670 | 4.160026 | 3.76 |
| 1 | 128 | 101,770 | 0.064304 | 0.218720 | 3.40 |
| 4 | 128 | 151,306 | 0.107763 | 0.340116 | 3.16 |
| 8 | 128 | 217,354 | 0.167019 | 0.499003 | 2.99 |

The small-width points are noisy, so both repeats are shown for widths 1, 2, 4
and 8:

| width | params | run 1 Athena | run 1 nf | run 1 nf/Athena | run 2 Athena | run 2 nf | run 2 nf/Athena |
|---|---|---|---|---|---|---|---|
| 1 | 807 | 0.014256 | 0.017317 | 1.22 | 0.013215 | 0.013359 | 1.01 |
| 2 | 1,606 | 0.015729 | 0.011819 | 0.75 | 0.014779 | 0.016431 | 1.11 |
| 4 | 3,210 | 0.016197 | 0.013297 | 0.82 | 0.015814 | 0.016047 | 1.01 |
| 8 | 6,442 | 0.018804 | 0.019952 | 1.06 | 0.017291 | 0.019837 | 1.15 |

No robust crossover was located. In the 807-6,442 parameter range the
neural-fortran/Athena ratio flips between repeats: neural-fortran was faster at
widths 2 and 4 in run 1 (0.75x and 0.82x), while Athena was faster at those
widths in run 2 (1.11x and 1.01x). Width 1 was effectively tied in run 2
(1.01x) after Athena led in run 1 (1.22x), and width 8 favoured Athena in both
runs (1.06x and 1.15x). These differences are comparable to the run-to-run
variation of 13-20 ms measurements, so no reliable crossover point can be
claimed; if one exists it is somewhere in this noisy width 2-8 band. In the
latest sweep Athena was faster at every width >= 16 (1.59x-3.76x), a margin well
above the small-width variation; the width-128 depth sweep was 3.0x-3.4x. The
dedicated batch-1 manual-loop sweep above confirms the protocol dependence: with
batch 1, neural-fortran remained faster at every tested size up to 20.0M
parameters, with the gap narrowing to about 2x but never crossing 1.0.

### Batch-size sweep

Median of three repetitions, 8,192 sample presentations per point,
`OMP_NUM_THREADS=1`. `relative` is neural-fortran / Athena: below 1.0 means
neural-fortran is faster; above 1.0 means Athena is faster.

| depth | width | params | batch | steps | Athena (s) | neural-fortran (s) | relative (nf / Athena) | samples/s |
|---|---|---|---|---|---|---|---|---|
| 2 | 16 | 13,002 | 1 | 8,192 | 0.255590 | 0.076748 | 0.300 | 32,051 |
| 2 | 16 | 13,002 | 2 | 4,096 | 0.189500 | 0.052384 | 0.276 | 43,230 |
| 2 | 16 | 13,002 | 4 | 2,048 | 0.086587 | 0.043619 | 0.504 | 94,610 |
| 2 | 16 | 13,002 | 8 | 1,024 | 0.050073 | 0.036666 | 0.732 | 163,601 |
| 2 | 16 | 13,002 | 16 | 512 | 0.030847 | 0.033737 | 1.094 | 265,569 |
| 2 | 16 | 13,002 | 32 | 256 | 0.020260 | 0.032411 | 1.600 | 404,344 |
| 2 | 128 | 118,282 | 1 | 8,192 | 1.725456 | 0.614814 | 0.356 | 4,748 |
| 2 | 128 | 118,282 | 2 | 4,096 | 0.879469 | 0.436357 | 0.496 | 9,315 |
| 2 | 128 | 118,282 | 4 | 2,048 | 0.452686 | 0.337946 | 0.747 | 18,096 |
| 2 | 128 | 118,282 | 8 | 1,024 | 0.237771 | 0.291693 | 1.227 | 34,453 |
| 2 | 128 | 118,282 | 16 | 512 | 0.131930 | 0.269203 | 2.040 | 62,094 |
| 2 | 128 | 118,282 | 32 | 256 | 0.079495 | 0.256768 | 3.230 | 103,051 |
| 2 | 1024 | 1,863,690 | 1 | 8,192 | 26.023182 | 9.921680 | 0.381 | 315 |
| 2 | 1024 | 1,863,690 | 2 | 4,096 | 13.997858 | 6.720265 | 0.480 | 585 |
| 2 | 1024 | 1,863,690 | 4 | 2,048 | 6.823483 | 5.210650 | 0.764 | 1,201 |
| 2 | 1024 | 1,863,690 | 8 | 1,024 | 3.517273 | 4.463307 | 1.269 | 2,329 |
| 2 | 1024 | 1,863,690 | 16 | 512 | 1.801628 | 4.099336 | 2.275 | 4,547 |
| 2 | 1024 | 1,863,690 | 32 | 256 | 1.004614 | 3.891390 | 3.874 | 8,154 |
| 8 | 128 | 217,354 | 1 | 8,192 | 3.185268 | 1.140560 | 0.358 | 2,572 |
| 8 | 128 | 217,354 | 2 | 4,096 | 1.654027 | 0.808449 | 0.489 | 4,953 |
| 8 | 128 | 217,354 | 4 | 2,048 | 0.862135 | 0.642640 | 0.745 | 9,502 |
| 8 | 128 | 217,354 | 8 | 1,024 | 0.460265 | 0.558870 | 1.214 | 17,798 |
| 8 | 128 | 217,354 | 16 | 512 | 0.262128 | 0.516947 | 1.972 | 31,252 |
| 8 | 128 | 217,354 | 32 | 256 | 0.161631 | 0.495677 | 3.067 | 50,683 |

The crossover is stable across two sweeps. neural-fortran is faster at batch 1,
2 and 4 for every architecture. Athena takes over at batch 8 for `(2,128)`,
`(2,1024)` and `(8,128)`, and at batch 16 for the smallest `(2,16)` network:

| architecture | batch 4 relative | batch 8 relative | batch 16 relative | batch 32 relative |
|---|---|---|---|---|
| (2,16) | 0.504 | 0.732 | 1.094 | 1.600 |
| (2,128) | 0.747 | 1.227 | 2.040 | 3.230 |
| (2,1024) | 0.764 | 1.269 | 2.275 | 3.874 |
| (8,128) | 0.745 | 1.214 | 1.972 | 3.067 |

The ratios at the crossing were consistent in the other sweep: `(2,16)` was
0.770 at batch 8 and 1.138 at batch 16; `(2,128)` was 0.760 at batch 4 and
1.240 at batch 8; `(2,1024)` was 0.772 and 1.226; `(8,128)` was 0.732 and
1.169. At batch 32 Athena is 1.60x faster on `(2,16)`, 3.23x on `(2,128)`,
3.87x on `(2,1024)` and 3.07x on `(8,128)`.

This directly explains the earlier batch-1 vs batch-32 comparison: the winner
flips between batch 4 and 8 for the larger/deeper networks, and between batch 8
and 16 for the smallest network. The new batch-32 rows are consistent with the
existing 14-point table within run-to-run variation, for example `(2,128)` at
0.079495 s / 0.256768 s here versus 0.078337 s / 0.265075 s there.

Limitations: this is a representative four-architecture subset, not a full
Cartesian product over all 14 architectures. It measures the `train` API, so
neural-fortran still samples batches with replacement while Athena shuffles.
Targets are synthetic and input-independent, so this is a throughput and timing
benchmark, not a convergence comparison. Timings are single-threaded and
machine-specific, and Athena's per-epoch summary writes remain inside the timed
region. Batch 1 here is `net%train` with batch size 1, not the manual-loop
batch-1 protocol measured in the previous section.

### Simple function

| library | wall (s) | CPU (s) | final MSE |
|---|---|---|---|
| Athena | 0.00295 | 0.00277 | 2.78e-15 |
| neural-fortran | 0.000862 | 0.000864 | 1.30e-13 |

One 501-step pass, timed with the nanosecond wall clock. Wall times varied
between processes; the table shows the latest full run, while warm repeated
runs after the release-order fix were about 2.81–3.20 ms (Athena) and 0.30 ms
(neural-fortran). Both networks fit the two targets to near machine precision.

### Sine function

| library | train wall (s) | train CPU (s) | test MSE |
|---|---|---|---|
| Athena | 0.425 | 0.425 | 3.73e-03 |
| neural-fortran | 0.0654 | 0.0654 | 4.21e-03 |

Athena's peak RSS for this run was 3.7 MB. The final MSE depends on
initialisation and is not a convergence claim. The timed work is the same
number of samples, layers, batch size and effective optimiser steps.

## PyTorch equivalents and plotting

The Fortran benchmark apps also accept `--output PATH` to append their
`RESULT`-derived rows to a CSV file, and the `run*.sh` scripts honour an
`OUTPUT` environment variable (for example
`OUTPUT=results/fortran.csv ./run_dense.sh`). The CSV header is written only
when the file is missing or empty.

`pytorch_benchmarks.py` implements the same protocols with PyTorch on CPU,
MPS or CUDA. It writes rows to the same CSV schema and prints `RESULT`
key=value lines. `--device` accepts `cpu`, `mps`, `cuda` or `auto` (which
prefers MPS, then CUDA, then CPU), `--output` defaults to
`results/pytorch_<device>.csv`, `--repeats` controls the scaling sweeps
(default 3, median reported) and `--threads` sets the PyTorch CPU thread count
(default 1). The `simple`, `sine` and MNIST commands run once.

```sh
./run_pytorch_cpu.sh
./run_pytorch_gpu.sh                 # DEVICE=auto by default
DEVICE=mps ./run_pytorch_gpu.sh      # force MPS
```

Both wrappers accept `OUTPUT` and `MNIST_DIR` overrides. MNIST commands are
skipped with a message when the text data files are absent.

Plot one or more result files with:

```sh
python3 plot_benchmarks.py results/*.csv --output results/benchmarks.png
```

The plot script groups rows into one subplot per `benchmark`, plots `params`
against `samples_per_s` (override with `--metric`), and labels each line by
`library` and, when present, `device` and the thread count (for example
`pytorch (cpu, 4 threads)`). Older CSVs without a `threads` column keep the
`library (device)` label.

Shared CSV columns:

```text
benchmark,library,device,threads,depth,width,params,batch,samples,steps,repeats,train_s,cpu_s,samples_per_s,steps_per_s,us_per_step,test_acc,test_loss,test_mse,final_mse
```

The `threads` column records the configured OpenMP thread count for Fortran
rows and `torch.get_num_threads()` for PyTorch rows.
