# athena vs neural-fortran and PyTorch benchmarks

Matched training-time comparisons between athena, neural-fortran and PyTorch.
The dense pairs use identical architectures, data and optimiser-step counts, [with 2:1 learning rates to match effective gradients](#notes).
Timing covers the training call only; app-level construction, data loading and evaluation are excluded, but athena's internal input copy remains inside the timed call, so its numbers are conservative.

The suite also includes an athena-vs-PyTorch physics-informed neural network (PINN) benchmark for the 1D Burgers equation. neural-fortran has no PINN implementation, so that protocol compares only athena with PyTorch.

athena, neural-fortran and PyTorch tests were performed using the same precision (`real32`/`float32`, single precision).

## Benchmarks

| Benchmark | Protocol | Notes |
|---|---|---|
| `simple` | Batch-1 manual loop, 501 steps, `3 -> 5 tanh -> 2 sigmoid` | Final training MSE; wall and CPU time |
| `sine` | Batch-1 manual loop, 100,001 random samples, `1 -> 5 tanh -> 1 sigmoid` | Test MSE on 30 fixed points |
| `mnist` | One epoch convolutional MNIST, batch 32 | 1,563 athena batches vs 1,562 neural-fortran |
| `dense_mnist` | One epoch dense MNIST, 1,562 steps, 79,510 parameters | Identical MLP in both apps |
| `dense_scaling` | Dense depth/width sweep, 256 steps, synthetic 784 x 2,048 data | Arithmetic throughput, not convergence |
| `batch_scaling` | Four architectures x batch sizes 1-32 | 8,192 sample presentations per point |
| `manual_scaling` | Batch-1 manual loop, 2,048 steps | 16 sizes up to 20M parameters |
| `pinn_scaling` | Burgers PINN, 100 full-batch epochs, 1,600 points | athena vs PyTorch only; neither matched nor run under neural-fortran |

## Run

Build the Fortran apps from this directory:

```sh
fpm build --profile release --flag "-O3 -fopenmp"
```

Run the matched pairs (MNIST pairs are skipped when the data are absent):

```sh
MNIST_DIR=/path/to/MNIST-txt ./run.sh
MNIST_DIR=/path/to/MNIST-txt ./run_dense.sh
./run_batch_scaling.sh
./run_manual_scaling.sh
./run_pinn_scaling.sh
```

Each runner exports `OMP_NUM_THREADS=1` by default. Set `OUTPUT` to append CSV rows, for example:

```sh
OUTPUT=results/fortran.csv ./run_dense.sh
```

PyTorch equivalents:

```sh
./run_pytorch_cpu.sh
DEVICE=mps ./run_pytorch_gpu.sh
python3 pytorch_benchmarks.py all --device cpu --threads 4 \
  --output results/pytorch_cpu_4t.csv
python3 pytorch_benchmarks.py pinn-scaling --device cpu \
  --output results/pinn_pytorch_cpu.csv
```

## Results

> [!NOTE]
> The developers of athena do not want to make an overrarching claim about the relative performance of the three libraries, as they all have different use-cases and strengths.
> These benchmarks are indicators of the relative performance for athena's use-cases and other libraries are likely developed and optimised for different use-cases.
> The specific use-cases that athena is optimised for are dense and convolutional training, and physics-informed neural networks (PINNs).
> Benchmarks will be added in the future for block architectures, recurrent, and message-passing networks, which are other use-cases that athena focuses on supporting.
> The PyTorch benchmarks have tried to be optimised as much as possible, but the developers of athena are not PyTorch experts and cannot guarantee that the PyTorch code is optimal (for example, using numba or JIT compilation might improve performance, which has not been tested or presented here).
> athena has not been tested for GPU performance, and the developers do not know if it will even run on a GPU.
> The developers are aware that neural-fortran can be compiled using co-arrays, which provides it with parallel support, but this has not been tested as this benchmark is focused on single thread performance. See the [athena_threads benchmark](../athena_threads/README.md) for multi-threaded performance (but note that neural-fortran is not presented there as the athena developers have not looked into neural-fortran's multi-threading support, and currently expect that neural-fortran would outpace athena in multi-threaded scenarios).
> Even over the same number of steps, different initialisation of weights can sometimes lead to slowdown or speedup due to the optimisation landscape; this is not accounted for in the benchmarks.

The relative performance of athena versus neural-fortran (nf) ranges from 0.25x to 27.7x faster for athena, depending on the benchmark and architecture.
For batch sizes of 1, neural-fortran is faster than athena for small networks (up to ~4.1x at width 1), but athena is faster for larger networks (up to 2.8x faster beyond ~26K parameters).
As we move to batched training, athena becomes faster than neural-fortran for most architectures, with the crossover point between batch 2 and 4 for the smallest network tested (less than ~26K parameters), and at or before batch 1 for larger networks (tested up to ~20M parameters).
The scaling gets better with larger batch sizes, and, for the largest batch size (256) and network size (1,863,690 parameters), athena is up to 26.7x faster than neural-fortran.

All tests here have been observed on an Apple M2 Pro with gfortran 15.2 using `OMP_NUM_THREADS=1`.
Numbers are machine-specific.

### Dense scaling

Median of three repetitions, 256 steps per repetition.

<!-- BEGIN table:dense_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.0158 | 0.0179 | 0.0450 | 0.1765 | 1.13 |
| 2 | 2 | 1,606 | 0.0144 | 0.0122 | 0.0383 | 0.1748 | 0.85 |
| 2 | 4 | 3,210 | 0.0141 | 0.0133 | 0.0383 | 0.1667 | 0.94 |
| 2 | 8 | 6,442 | 0.0149 | 0.0186 | 0.0407 | 0.1809 | 1.25 |
| 2 | 16 | 13,002 | 0.0145 | 0.0314 | 0.0392 | 0.1725 | 2.17 |
| 2 | 32 | 26,506 | 0.0166 | 0.0633 | 0.0399 | 0.1731 | 3.82 |
| 2 | 64 | 55,050 | 0.0205 | 0.1200 | 0.0441 | 0.1653 | 5.85 |
| 1 | 128 | 101,770 | 0.0207 | 0.2113 | 0.0506 | 0.1306 | 10.23 |
| 2 | 128 | 118,282 | 0.0270 | 0.2445 | 0.0509 | 0.1987 | 9.04 |
| 4 | 128 | 151,306 | 0.0388 | 0.3290 | 0.0755 | 0.2695 | 8.48 |
| 8 | 128 | 217,354 | 0.0601 | 0.4810 | 0.1189 | 0.4722 | 8.00 |
| 2 | 256 | 269,322 | 0.0456 | 0.5414 | 0.0754 | 0.2415 | 11.87 |
| 2 | 512 | 669,706 | 0.0943 | 1.3231 | 0.1672 | 0.1902 | 14.04 |
| 2 | 1024 | 1,863,690 | 0.2391 | 3.7974 | 0.3793 | 0.1939 | 15.88 |
<!-- END table:dense_scaling -->

<img src="../../docs/images/dense_scaling.png" alt="Dense neural network benchmark results with batch size 32" width="800">

### Batch-size scaling

Median of three repetitions, 8,192 sample presentations per point.

<!-- BEGIN table:batch_scaling -->
| depth | width | params | batch | steps | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 16 | 13,002 | 1 | 8,192 | 0.1030 | 0.0738 | 0.9453 | 5.9032 | 0.717 |
| 2 | 128 | 118,282 | 1 | 8,192 | 0.3505 | 0.6003 | 1.5203 | 5.9558 | 1.713 |
| 8 | 128 | 217,354 | 1 | 8,192 | 0.6704 | 1.1340 | 3.5520 | 15.3578 | 1.692 |
| 2 | 1024 | 1,863,690 | 1 | 8,192 | 3.3329 | 9.7021 | 16.2996 | 6.2972 | 2.911 |
| 2 | 16 | 13,002 | 2 | 4,096 | 0.1019 | 0.0537 | 0.5116 | 2.7889 | 0.527 |
| 2 | 128 | 118,282 | 2 | 4,096 | 0.1760 | 0.4189 | 0.8265 | 2.8232 | 2.380 |
| 8 | 128 | 217,354 | 2 | 4,096 | 0.3867 | 0.8028 | 1.6453 | 7.3111 | 2.076 |
| 2 | 1024 | 1,863,690 | 2 | 4,096 | 2.2828 | 6.6449 | 6.6535 | 2.9363 | 2.911 |
| 2 | 16 | 13,002 | 4 | 2,048 | 0.0423 | 0.0421 | 0.3333 | 1.3762 | 0.995 |
| 2 | 128 | 118,282 | 4 | 2,048 | 0.0944 | 0.3307 | 0.4481 | 1.4101 | 3.502 |
| 8 | 128 | 217,354 | 4 | 2,048 | 0.2132 | 0.6359 | 0.8777 | 3.7568 | 2.983 |
| 2 | 1024 | 1,863,690 | 4 | 2,048 | 1.1669 | 5.1517 | 3.3749 | 1.5300 | 4.415 |
| 2 | 16 | 13,002 | 8 | 1,024 | 0.0266 | 0.0357 | 0.1647 | 0.6989 | 1.340 |
| 2 | 128 | 118,282 | 8 | 1,024 | 0.0588 | 0.2864 | 0.2277 | 0.6998 | 4.870 |
| 8 | 128 | 217,354 | 8 | 1,024 | 0.1255 | 0.5510 | 0.4251 | 1.8089 | 4.391 |
| 2 | 1024 | 1,863,690 | 8 | 1,024 | 0.6409 | 4.4303 | 1.9246 | 0.7465 | 6.913 |
| 2 | 16 | 13,002 | 16 | 512 | 0.0195 | 0.0345 | 0.0823 | 0.3440 | 1.774 |
| 2 | 128 | 118,282 | 16 | 512 | 0.0388 | 0.2642 | 0.1159 | 0.3605 | 6.817 |
| 8 | 128 | 217,354 | 16 | 512 | 0.0838 | 0.5092 | 0.2075 | 0.9347 | 6.074 |
| 2 | 1024 | 1,863,690 | 16 | 512 | 0.3686 | 4.0444 | 1.0205 | 0.3797 | 10.972 |
| 2 | 16 | 13,002 | 32 | 256 | 0.0157 | 0.0329 | 0.0440 | 0.1725 | 2.098 |
| 2 | 128 | 118,282 | 32 | 256 | 0.0293 | 0.2532 | 0.0574 | 0.1793 | 8.637 |
| 8 | 128 | 217,354 | 32 | 256 | 0.0620 | 0.4893 | 0.1154 | 0.4714 | 7.890 |
| 2 | 1024 | 1,863,690 | 32 | 256 | 0.2416 | 3.8519 | 0.4320 | 0.1941 | 15.945 |
| 2 | 16 | 13,002 | 128 | 64 | 0.0124 | 0.0316 | 0.0148 | 0.0584 | 2.547 |
| 2 | 128 | 118,282 | 128 | 64 | 0.0225 | 0.2446 | 0.0232 | 0.0621 | 10.861 |
| 8 | 128 | 217,354 | 128 | 64 | 0.0485 | 0.4737 | 0.0510 | 0.1405 | 9.777 |
| 2 | 1024 | 1,863,690 | 128 | 64 | 0.1590 | 3.7026 | 0.3379 | 0.0615 | 23.290 |
| 2 | 16 | 13,002 | 256 | 32 | 0.0111 | 0.0312 | 0.0115 | 0.0307 | 2.822 |
| 2 | 128 | 118,282 | 256 | 32 | 0.0212 | 0.2431 | 0.0188 | 0.0306 | 11.487 |
| 8 | 128 | 217,354 | 256 | 32 | 0.0464 | 0.4707 | 0.0392 | 0.0733 | 10.146 |
| 2 | 1024 | 1,863,690 | 256 | 32 | 0.1330 | 3.6945 | 0.2019 | 0.0330 | 27.773 |
<!-- END table:batch_scaling -->

<img src="../../docs/images/batch_scaling.png" alt="Batch scaling benchmark results" width="800">

### Manual-loop scaling (batch 1)

Median of three repetitions, 2,048 steps per repetition.

<!-- BEGIN table:manual_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.0187 | 0.0093 | 0.2183 | 1.4556 | 0.50 |
| 2 | 2 | 1,606 | 0.0206 | 0.0088 | 0.2175 | 1.4339 | 0.43 |
| 2 | 4 | 3,210 | 0.0195 | 0.0067 | 0.2192 | 1.4724 | 0.34 |
| 2 | 8 | 6,442 | 0.0211 | 0.0100 | 0.2203 | 1.4722 | 0.48 |
| 2 | 16 | 13,002 | 0.0242 | 0.0194 | 0.2247 | 1.4652 | 0.80 |
| 2 | 32 | 26,506 | 0.0382 | 0.0371 | 0.2486 | 1.4577 | 0.97 |
| 2 | 64 | 55,050 | 0.0497 | 0.0738 | 0.2778 | 1.4819 | 1.48 |
| 1 | 128 | 101,770 | 0.0635 | 0.1318 | 0.2774 | 1.1169 | 2.08 |
| 2 | 128 | 118,282 | 0.0833 | 0.1545 | 0.3749 | 1.4723 | 1.85 |
| 4 | 128 | 151,306 | 0.1079 | 0.2006 | 0.5010 | 2.2714 | 1.86 |
| 8 | 128 | 217,354 | 0.1557 | 0.2871 | 0.8745 | 3.8268 | 1.84 |
| 2 | 256 | 269,322 | 0.1454 | 0.3429 | 0.5462 | 1.5207 | 2.36 |
| 2 | 512 | 669,706 | 0.3254 | 0.8335 | 1.5255 | 1.5576 | 2.56 |
| 2 | 1024 | 1,863,690 | 0.8277 | 2.4355 | 4.1482 | 1.5894 | 2.94 |
| 2 | 2048 | 5,824,522 | 3.7685 | 9.3678 | 7.7223 | 2.0015 | 2.49 |
| 2 | 4096 | 20,037,642 | 18.5135 | 36.6367 | 34.2223 | 6.6139 | 1.98 |
<!-- END table:manual_scaling -->

<img src="../../docs/images/manual_scaling.png" alt="Manual-loop scaling benchmark results with batch size 1" width="800">

### PINN scaling

Median of three repetitions, 100 full-batch epochs per repetition.
Each epoch presents 1,000 collocation points, 200 initial points and 200 points on each boundary.
athena and PyTorch use their own weight initialisation, so the final composite loss in `test_loss` is indicative only; this is a timing and throughput benchmark rather than a convergence comparison.
neural-fortran has no PINN implementation, so only athena and PyTorch are compared.

<!-- BEGIN table:pinn_scaling -->
| depth | width | params | athena (s) | pytorch cpu (s) | pytorch mps (s) | relative (pytorch cpu / athena) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 8 | 249 | 0.1823 | 0.1828 | 1.1512 | 1.00 |
| 4 | 16 | 881 | 0.2091 | 0.2462 | 1.2100 | 1.18 |
| 2 | 50 | 2,751 | 0.2893 | 0.2563 | 0.8265 | 0.89 |
| 4 | 32 | 3,297 | 0.3031 | 0.3288 | 1.2570 | 1.08 |
| 4 | 50 | 7,851 | 0.5627 | 0.5060 | 1.2812 | 0.90 |
| 4 | 64 | 12,737 | 0.5778 | 0.5220 | 1.2830 | 0.90 |
| 6 | 50 | 12,951 | 0.8550 | 0.7053 | 1.7825 | 0.82 |
| 8 | 50 | 18,051 | 1.1409 | 0.9142 | 2.2728 | 0.80 |
| 4 | 128 | 50,049 | 1.2251 | 1.0653 | 1.3088 | 0.87 |
<!-- END table:pinn_scaling -->

<img src="../../docs/images/pinn_scaling.png" alt="PINN scaling benchmark results with batch size 1" width="800">

### Dense MNIST

One epoch, 1,562 steps, 79,510 parameters.

<!-- BEGIN table:dense_mnist -->
| library | params | train wall (s) | train CPU (s) | samples/s | test accuracy |
| --- | --- | --- | --- | --- | --- |
| athena | 79,510 | 0.1710 | 0.1710 | 292,236 | 0.9160 |
| neural-fortran | 79,510 | 1.0216 | 1.0215 | 48,927 | 0.8483 |
| pytorch cpu | 79,510 | 0.2557 | 0.2557 | 195,507 | 0.9063 |
| pytorch mps | 79,510 | 0.8975 |  | 55,695 | 0.9053 |
<!-- END table:dense_mnist -->

### Convolutional MNIST

One epoch; athena processes a final 16-row batch.

<!-- BEGIN table:mnist -->
| library | params | train (s) | test accuracy |
| --- | --- | --- | --- |
| athena | 542,230 | 3.383 | 0.7791 |
| neural-fortran | 542,230 | 58.823 | 0.3468 |
| pytorch cpu | 542,230 | 7.726 | 0.2384 |
| pytorch mps | 542,230 | 1.5743 | 0.2342 |
<!-- END table:mnist -->

### Simple function

One 501-step pass.

<!-- BEGIN table:simple -->
| library | wall (s) | CPU (s) | final MSE |
| --- | --- | --- | --- |
| athena | 0.003108 | 0.00311 | 2.7756e-15 |
| neural-fortran | 0.000403 | 0.000405 | 1.299e-13 |
| pytorch cpu | 0.063019 | 0.053353 | 4.8017e-15 |
| pytorch mps | 0.34492 |  | 6.356e-15 |
<!-- END table:simple -->

### Sine function

100,001 iterations.

<!-- BEGIN table:sine -->
| library | train wall (s) | train CPU (s) | test MSE |
| --- | --- | --- | --- |
| athena | 0.49841 | 0.49834 | 0.0037342 |
| neural-fortran | 0.053845 | 0.053816 | 0.0042127 |
| pytorch cpu | 10.045 | 10.041 | 0.00065956 |
| pytorch mps | 54.663 |  | 0.00074372 |
<!-- END table:sine -->

## CSV schema

```text
benchmark,library,device,threads,depth,width,params,batch,samples,steps,repeats,train_s,cpu_s,samples_per_s,steps_per_s,us_per_step,test_acc,test_loss,test_mse,final_mse
```

`threads` records the OpenMP thread count for Fortran rows and
`torch.get_num_threads()` for PyTorch rows. `samples` is the dataset size
(sample presentations per epoch), and `samples_per_s` is all epoch
presentations divided by wall time, so batch sweeps use `samples x epochs`.
Fields that do not apply to a benchmark are blank.

## Tables and plots

To generate the tables, run the benchmarks with `OUTPUT=results/...` first; a fresh clone has no CSV files.
The published tables compare the two Fortran libraries; the PyTorch scripts write rows to the same CSV, and the table tool adds `pytorch <device> (s)` columns when those rows are present.

Print markdown tables from one or more result files:

```sh
python3 make_tables.py results/*.csv
```

Replace the marker-delimited tables in a README:

```sh
python3 make_tables.py results/*.csv --update README.md
```

Later rows override earlier rows for the same library and configuration, so append order matters.

Plot parameters against throughput:

```sh
python3 plot_benchmarks.py results/*.csv --output results/benchmarks.png
```

## Notes

- Convolutional MNIST is a near-match (1,563 for athena and PyTorch vs 1,562 batches
  for neural-fortran); its accuracy is
  indicative, not a library-quality comparison.
- neural-fortran samples batches with replacement while athena shuffles, and the
  libraries initialise weights differently, so accuracy differences are not
  attributable to the libraries.
- Synthetic targets make the scaling sweeps throughput benchmarks rather than
  convergence comparisons.
- athena's input copy is inside the timed `train` call, which biases its times
  conservatively.
- The dense and scaling results use `OMP_NUM_THREADS=1`, the runners pin it by default,
  and the CSV `threads` column records the actual count for every row.
- neural-fortran's MSE is sum/n (and same for PyTorch, the athena developers believe) while athena's is
  mean/2, so the learning rate athena is double that of the other libraries to match effective gradients.
