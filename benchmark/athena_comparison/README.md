# athena vs neural-fortran and PyTorch benchmarks

Matched training-time comparisons between athena, neural-fortran and PyTorch.
The dense pairs use identical architectures, data and optimiser-step counts, with 2:1 learning rates to match effective gradients.
Timing covers the training call only; app-level construction, data loading and evaluation are excluded, but athena's internal input copy remains inside the timed call, so its numbers are conservative.

The suite also includes an athena-vs-PyTorch physics-informed neural network (PINN) benchmark for the 1D Burgers equation. neural-fortran has no PINN implementation, so that protocol compares only athena with PyTorch.

The convolutional MNIST pair is the documented near-match: athena runs 1,563 ceil-based batches against neural-fortran's 1,562, at the same nominal learning rate.
The dense and scaling results use `OMP_NUM_THREADS=1`, the runners pin it by default, and the CSV `threads` column records the actual count for every row.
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
fpm build --profile release --flag "-O3 -fopenmp" --link-flag "-fopenmp"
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

## Tables and plots

Run the benchmarks with `OUTPUT=results/...` first; a fresh clone has no CSV files.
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

## Results

athena is up to 14.7x faster than neural-fortran for batched dense training (2.2-14.7x at batch 32; the crossover is between batch 2 and 4 for the smallest network tested, and at or before batch 1 for larger networks) and 5.4x faster on dense MNIST.
Neural-fortran is faster only for small batch-1 manual loops (up to ~3.3x at width 1); the crossover is around 26K parameters (width 32), and athena is up to 2.8x faster beyond that up to 20M parameters.

Observed on an Apple M2 Pro with gfortran 15.2. Dense and scaling results use `OMP_NUM_THREADS=1`; the CSV `threads` column records the actual count.
Numbers are machine-specific.

### Dense scaling

Median of three repetitions, 256 steps per repetition.

<!-- BEGIN table:dense_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.013004 | 0.013291 | 0.040333 | 0.216229 | 1.02 |
| 2 | 2 | 1,606 | 0.014091 | 0.018397 | 0.041675 | 0.206429 | 1.31 |
| 2 | 4 | 3,210 | 0.014392 | 0.014689 | 0.041226 | 0.217776 | 1.02 |
| 2 | 8 | 6,442 | 0.014644 | 0.020316 | 0.039683 | 0.218182 | 1.39 |
| 2 | 16 | 13,002 | 0.015049 | 0.032391 | 0.040543 | 0.215085 | 2.15 |
| 2 | 32 | 26,506 | 0.017427 | 0.063083 | 0.042585 | 0.209075 | 3.62 |
| 2 | 64 | 55,050 | 0.024358 | 0.122854 | 0.046421 | 0.215065 | 5.04 |
| 2 | 128 | 118,282 | 0.032753 | 0.251977 | 0.052837 | 0.212115 | 7.69 |
| 2 | 256 | 269,322 | 0.055619 | 0.557217 | 0.081805 | 0.220500 | 10.02 |
| 2 | 512 | 669,706 | 0.110154 | 1.383174 | 0.167175 | 0.231070 | 12.56 |
| 2 | 1024 | 1,863,690 | 0.287255 | 3.843606 | 0.366447 | 0.232373 | 13.38 |
| 1 | 128 | 101,770 | 0.026504 | 0.215581 | 0.045474 | 0.150973 | 8.13 |
| 4 | 128 | 151,306 | 0.048903 | 0.334570 | 0.085828 | 0.318747 | 6.84 |
| 8 | 128 | 217,354 | 0.077503 | 0.494345 | 0.133912 | 0.523933 | 6.38 |
<!-- END table:dense_scaling -->

### Batch-size scaling

Median of three repetitions, 8,192 sample presentations per point.

<!-- BEGIN table:batch_scaling -->
| depth | width | params | batch | steps | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 16 | 13,002 | 1 | 8,192 | 0.102174 | 0.075027 | 1.066072 | 7.055574 | 0.734 |
| 2 | 16 | 13,002 | 2 | 4,096 | 0.094395 | 0.054033 | 0.557052 | 3.328344 | 0.572 |
| 2 | 16 | 13,002 | 4 | 2,048 | 0.040581 | 0.042577 | 0.300815 | 1.690942 | 1.049 |
| 2 | 16 | 13,002 | 8 | 1,024 | 0.025809 | 0.037098 | 0.151508 | 0.825340 | 1.437 |
| 2 | 16 | 13,002 | 16 | 512 | 0.020105 | 0.034908 | 0.077514 | 0.421162 | 1.736 |
| 2 | 16 | 13,002 | 32 | 256 | 0.014904 | 0.033346 | 0.041164 | 0.213487 | 2.237 |
| 2 | 128 | 118,282 | 1 | 8,192 | 0.350880 | 0.605191 | 1.553101 | 7.234214 | 1.725 |
| 2 | 128 | 118,282 | 2 | 4,096 | 0.171854 | 0.424277 | 0.893680 | 3.386538 | 2.469 |
| 2 | 128 | 118,282 | 4 | 2,048 | 0.098458 | 0.332825 | 0.394654 | 1.665641 | 3.380 |
| 2 | 128 | 118,282 | 8 | 1,024 | 0.061181 | 0.289494 | 0.219413 | 0.883866 | 4.732 |
| 2 | 128 | 118,282 | 16 | 512 | 0.045359 | 0.266746 | 0.100504 | 0.431781 | 5.881 |
| 2 | 128 | 118,282 | 32 | 256 | 0.032845 | 0.254507 | 0.067301 | 0.213182 | 7.749 |
| 2 | 1024 | 1,863,690 | 1 | 8,192 | 3.394207 | 9.537094 | 15.919026 | 7.609627 | 2.810 |
| 2 | 1024 | 1,863,690 | 2 | 4,096 | 2.258798 | 6.631280 | 6.641909 | 3.457267 | 2.936 |
| 2 | 1024 | 1,863,690 | 4 | 2,048 | 1.171567 | 5.137569 | 3.360276 | 1.751598 | 4.385 |
| 2 | 1024 | 1,863,690 | 8 | 1,024 | 0.657243 | 4.393411 | 1.733685 | 0.886450 | 6.685 |
| 2 | 1024 | 1,863,690 | 16 | 512 | 0.381369 | 4.027997 | 0.807605 | 0.452706 | 10.562 |
| 2 | 1024 | 1,863,690 | 32 | 256 | 0.260633 | 3.837678 | 0.384155 | 0.230881 | 14.724 |
| 8 | 128 | 217,354 | 1 | 8,192 | 0.721609 | 1.137930 | 3.312145 | 18.277035 | 1.577 |
| 8 | 128 | 217,354 | 2 | 4,096 | 0.381359 | 0.811101 | 1.725238 | 8.521750 | 2.127 |
| 8 | 128 | 217,354 | 4 | 2,048 | 0.218770 | 0.639218 | 0.856210 | 4.225228 | 2.922 |
| 8 | 128 | 217,354 | 8 | 1,024 | 0.144173 | 0.557430 | 0.435764 | 2.132207 | 3.866 |
| 8 | 128 | 217,354 | 16 | 512 | 0.099475 | 0.515409 | 0.237240 | 1.054700 | 5.181 |
| 8 | 128 | 217,354 | 32 | 256 | 0.078616 | 0.495715 | 0.129340 | 0.522374 | 6.306 |
<!-- END table:batch_scaling -->

### Manual-loop scaling (batch 1)

Median of three repetitions, 2,048 steps per repetition.

<!-- BEGIN table:manual_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.023819 | 0.007525 | 0.247083 | 1.720084 | 0.32 |
| 2 | 2 | 1,606 | 0.020510 | 0.006205 | 0.236497 | 1.676001 | 0.30 |
| 2 | 4 | 3,210 | 0.019385 | 0.007468 | 0.238750 | 1.734687 | 0.39 |
| 2 | 8 | 6,442 | 0.021093 | 0.010649 | 0.239443 | 1.710241 | 0.50 |
| 2 | 16 | 13,002 | 0.023905 | 0.020178 | 0.244268 | 1.676794 | 0.84 |
| 2 | 32 | 26,506 | 0.035655 | 0.037790 | 0.269056 | 1.714341 | 1.06 |
| 2 | 64 | 55,050 | 0.049408 | 0.073151 | 0.283491 | 1.776856 | 1.48 |
| 2 | 128 | 118,282 | 0.084736 | 0.150275 | 0.447585 | 1.792093 | 1.77 |
| 2 | 256 | 269,322 | 0.149944 | 0.336916 | 0.532816 | 1.828687 | 2.25 |
| 2 | 512 | 669,706 | 0.343832 | 0.832157 | 1.458003 | 1.803055 | 2.42 |
| 2 | 1024 | 1,863,690 | 0.859097 | 2.399952 | 4.159717 | 1.882994 | 2.79 |
| 1 | 128 | 101,770 | 0.066736 | 0.128708 | 0.291073 | 1.313476 | 1.93 |
| 4 | 128 | 151,306 | 0.115223 | 0.194218 | 0.546791 | 2.645410 | 1.69 |
| 8 | 128 | 217,354 | 0.165284 | 0.283230 | 0.832323 | 4.575933 | 1.71 |
| 2 | 2048 | 5,824,522 | 3.830043 | 9.288147 | 7.778202 | 1.892778 | 2.43 |
| 2 | 4096 | 20,037,642 | 18.645963 | 36.693172 | 34.426318 | 6.281083 | 1.97 |
<!-- END table:manual_scaling -->

### PINN scaling

Median of three repetitions, 100 full-batch epochs per repetition.
Each epoch presents 1,000 collocation points, 200 initial points and 200 points on each boundary.
athena and PyTorch use their own weight initialisation, so the final composite loss in `test_loss` is indicative only; this is a timing and throughput benchmark rather than a convergence comparison.
neural-fortran has no PINN implementation, so only athena and PyTorch are compared.

<!-- BEGIN table:pinn_scaling -->
| depth | width | params | athena (s) | pytorch cpu (s) | pytorch mps (s) | relative (pytorch cpu / athena) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 8 | 249 | 0.185131 | 0.182168 | 1.292713 | 0.98 |
| 4 | 16 | 881 | 0.213606 | 0.235797 | 1.362136 | 1.10 |
| 2 | 50 | 2,751 | 0.305611 | 0.262638 | 0.896582 | 0.86 |
| 4 | 32 | 3,297 | 0.325205 | 0.328600 | 1.396134 | 1.01 |
| 4 | 50 | 7,851 | 0.598929 | 0.477515 | 1.573742 | 0.80 |
| 4 | 64 | 12,737 | 0.635038 | 0.508752 | 1.537198 | 0.80 |
| 6 | 50 | 12,951 | 0.909024 | 0.713752 | 1.947099 | 0.79 |
| 8 | 50 | 18,051 | 1.213372 | 0.963439 | 2.481936 | 0.79 |
| 4 | 128 | 50,049 | 1.303282 | 1.077652 | 1.529757 | 0.83 |
<!-- END table:pinn_scaling -->

### Dense MNIST

One epoch, 1,562 steps, 79,510 parameters.

<!-- BEGIN table:dense_mnist -->
| library | params | train wall (s) | train CPU (s) | samples/s | test accuracy |
| --- | --- | --- | --- | --- | --- |
| athena | 79,510 | 0.1934 | 0.1934 | 258,494 | 0.9160 |
| neural-fortran | 79,510 | 1.0399 | 1.0398 | 48,063 | 0.8483 |
| pytorch cpu | 79,510 | 0.3054 | 0.3047 | 163,653 | 0.9063 |
| pytorch mps | 79,510 | 1.9746 |  | 25,313 | 0.9053 |
<!-- END table:dense_mnist -->

### Convolutional MNIST

One epoch; athena processes a final 16-row batch.

<!-- BEGIN table:mnist -->
| library | params | train (s) | test accuracy |
| --- | --- | --- | --- |
| athena | 542,230 | 4.164 | 0.7791 |
| neural-fortran | 542,230 | 65.811 | 0.3468 |
| pytorch cpu | 542,230 | 7.7243 | 0.2384 |
| pytorch mps | 542,230 | 2.0157 | 0.2342 |
<!-- END table:mnist -->

### Simple function

One 501-step pass.

<!-- BEGIN table:simple -->
| library | wall (s) | CPU (s) | final MSE |
| --- | --- | --- | --- |
| athena | 0.002451 | 0.002446 | 2.7756e-15 |
| neural-fortran | 0.000308 | 0.000309 | 1.299e-13 |
| pytorch cpu | 0.070497 | 0.056625 | 4.8017e-15 |
| pytorch mps | 0.41036 |  | 6.356e-15 |
<!-- END table:simple -->

### Sine function

100,001 iterations.

<!-- BEGIN table:sine -->
| library | train wall (s) | train CPU (s) | test MSE |
| --- | --- | --- | --- |
| athena | 0.45087 | 0.45063 | 0.0037342 |
| neural-fortran | 0.057551 | 0.057413 | 0.0042127 |
| pytorch cpu | 11.229 | 11.205 | 0.00065956 |
| pytorch mps | 67.013 |  | 0.00074372 |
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

## Notes

- Convolutional MNIST is a near-match (1,563 vs 1,562 batches); its accuracy is
  indicative, not a library-quality comparison.
- neural-fortran samples batches with replacement while athena shuffles, and the
  libraries initialise weights differently, so accuracy differences are not
  attributable to the libraries.
- Synthetic targets make the scaling sweeps throughput benchmarks rather than
  convergence comparisons.
- athena's input copy is inside the timed `train` call, which biases its times
  conservatively.
