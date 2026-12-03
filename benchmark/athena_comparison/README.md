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

athena is up to 16.0x faster than neural-fortran for batched dense training (2.1-16.0x at batch 32; the crossover is between batch 2 and 4 for the smallest network tested, and at or before batch 1 for larger networks) and 6.0x faster on dense MNIST.
Neural-fortran is faster only for small batch-1 manual loops (up to ~4.1x at width 1); the crossover is around 26K parameters (width 32), and athena is up to 2.8x faster beyond that up to 20M parameters.

Observed on an Apple M2 Pro with gfortran 15.2. Dense and scaling results use `OMP_NUM_THREADS=1`; the CSV `threads` column records the actual count.
Numbers are machine-specific.

### Dense scaling

Median of three repetitions, 256 steps per repetition.

<!-- BEGIN table:dense_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.014505 | 0.015450 | 0.045023 | 0.176472 | 1.07 |
| 2 | 2 | 1,606 | 0.014503 | 0.012898 | 0.038272 | 0.174808 | 0.89 |
| 2 | 4 | 3,210 | 0.014300 | 0.013697 | 0.038270 | 0.166671 | 0.96 |
| 2 | 8 | 6,442 | 0.014607 | 0.019449 | 0.040659 | 0.180852 | 1.33 |
| 2 | 16 | 13,002 | 0.014688 | 0.032371 | 0.039190 | 0.172453 | 2.20 |
| 2 | 32 | 26,506 | 0.016831 | 0.064257 | 0.039902 | 0.173093 | 3.82 |
| 2 | 64 | 55,050 | 0.020980 | 0.127541 | 0.044076 | 0.165344 | 6.08 |
| 1 | 128 | 101,770 | 0.022237 | 0.218773 | 0.050640 | 0.130589 | 9.84 |
| 2 | 128 | 118,282 | 0.028209 | 0.258114 | 0.050886 | 0.198707 | 9.15 |
| 4 | 128 | 151,306 | 0.041703 | 0.339992 | 0.075535 | 0.269540 | 8.15 |
| 8 | 128 | 217,354 | 0.063119 | 0.500701 | 0.118860 | 0.472219 | 7.93 |
| 2 | 256 | 269,322 | 0.046737 | 0.575068 | 0.075417 | 0.241545 | 12.30 |
| 2 | 512 | 669,706 | 0.096274 | 1.394472 | 0.167247 | 0.190152 | 14.48 |
| 2 | 1024 | 1,863,690 | 0.242971 | 3.919942 | 0.379250 | 0.193931 | 16.13 |
<!-- END table:dense_scaling -->

### Batch-size scaling

Median of three repetitions, 8,192 sample presentations per point.

<!-- BEGIN table:batch_scaling -->
| depth | width | params | batch | steps | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 16 | 13,002 | 1 | 8,192 | 0.103311 | 0.073931 | 0.945262 | 5.903192 | 0.716 |
| 2 | 128 | 118,282 | 1 | 8,192 | 0.357733 | 0.616002 | 1.520308 | 5.955800 | 1.722 |
| 8 | 128 | 217,354 | 1 | 8,192 | 0.683349 | 1.153625 | 3.551971 | 15.357823 | 1.688 |
| 2 | 1024 | 1,863,690 | 1 | 8,192 | 3.492825 | 9.721576 | 16.299616 | 6.297244 | 2.783 |
| 2 | 16 | 13,002 | 2 | 4,096 | 0.098206 | 0.052313 | 0.511573 | 2.788873 | 0.533 |
| 2 | 128 | 118,282 | 2 | 4,096 | 0.179738 | 0.430941 | 0.826498 | 2.823231 | 2.398 |
| 8 | 128 | 217,354 | 2 | 4,096 | 0.393952 | 0.819830 | 1.645292 | 7.311105 | 2.081 |
| 2 | 1024 | 1,863,690 | 2 | 4,096 | 2.343521 | 6.792180 | 6.653498 | 2.936316 | 2.898 |
| 2 | 16 | 13,002 | 4 | 2,048 | 0.041003 | 0.041393 | 0.333314 | 1.376170 | 1.010 |
| 2 | 128 | 118,282 | 4 | 2,048 | 0.098910 | 0.340225 | 0.448144 | 1.410135 | 3.440 |
| 8 | 128 | 217,354 | 4 | 2,048 | 0.218865 | 0.651247 | 0.877685 | 3.756753 | 2.976 |
| 2 | 1024 | 1,863,690 | 4 | 2,048 | 1.190776 | 5.231421 | 3.374873 | 1.529998 | 4.393 |
| 2 | 16 | 13,002 | 8 | 1,024 | 0.026730 | 0.035775 | 0.164726 | 0.698949 | 1.338 |
| 2 | 128 | 118,282 | 8 | 1,024 | 0.059193 | 0.294803 | 0.227672 | 0.699818 | 4.980 |
| 8 | 128 | 217,354 | 8 | 1,024 | 0.131351 | 0.567671 | 0.425090 | 1.808876 | 4.322 |
| 2 | 1024 | 1,863,690 | 8 | 1,024 | 0.647786 | 4.477029 | 1.924588 | 0.746478 | 6.911 |
| 2 | 16 | 13,002 | 16 | 512 | 0.018868 | 0.033045 | 0.082270 | 0.344036 | 1.751 |
| 2 | 128 | 118,282 | 16 | 512 | 0.039224 | 0.271955 | 0.115925 | 0.360458 | 6.933 |
| 8 | 128 | 217,354 | 16 | 512 | 0.086614 | 0.523718 | 0.207466 | 0.934711 | 6.047 |
| 2 | 1024 | 1,863,690 | 16 | 512 | 0.368833 | 4.098698 | 1.020473 | 0.379654 | 11.113 |
| 2 | 16 | 13,002 | 32 | 256 | 0.014885 | 0.031817 | 0.043952 | 0.172452 | 2.138 |
| 2 | 128 | 118,282 | 32 | 256 | 0.029006 | 0.258687 | 0.057365 | 0.179340 | 8.918 |
| 8 | 128 | 217,354 | 32 | 256 | 0.065822 | 0.503734 | 0.115434 | 0.471379 | 7.653 |
| 2 | 1024 | 1,863,690 | 32 | 256 | 0.245264 | 3.915281 | 0.431971 | 0.194138 | 15.964 |
<!-- END table:batch_scaling -->

### Manual-loop scaling (batch 1)

Median of three repetitions, 2,048 steps per repetition.

<!-- BEGIN table:manual_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | pytorch cpu (s) | pytorch mps (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.020917 | 0.005144 | 0.218284 | 1.455561 | 0.25 |
| 2 | 2 | 1,606 | 0.020659 | 0.005068 | 0.217453 | 1.433908 | 0.25 |
| 2 | 4 | 3,210 | 0.019535 | 0.007266 | 0.219169 | 1.472402 | 0.37 |
| 2 | 8 | 6,442 | 0.021227 | 0.010258 | 0.220339 | 1.472249 | 0.48 |
| 2 | 16 | 13,002 | 0.024489 | 0.018243 | 0.224696 | 1.465204 | 0.74 |
| 2 | 32 | 26,506 | 0.036935 | 0.037009 | 0.248584 | 1.457658 | 1.00 |
| 2 | 64 | 55,050 | 0.051923 | 0.073848 | 0.277822 | 1.481892 | 1.42 |
| 1 | 128 | 101,770 | 0.067212 | 0.130359 | 0.277406 | 1.116885 | 1.94 |
| 2 | 128 | 118,282 | 0.084466 | 0.153950 | 0.374926 | 1.472328 | 1.82 |
| 4 | 128 | 151,306 | 0.113486 | 0.198000 | 0.500984 | 2.271409 | 1.74 |
| 8 | 128 | 217,354 | 0.163903 | 0.288830 | 0.874500 | 3.826796 | 1.76 |
| 2 | 256 | 269,322 | 0.151436 | 0.341713 | 0.546250 | 1.520675 | 2.26 |
| 2 | 512 | 669,706 | 0.337126 | 0.842815 | 1.525465 | 1.557552 | 2.50 |
| 2 | 1024 | 1,863,690 | 0.864033 | 2.421330 | 4.148202 | 1.589371 | 2.80 |
| 2 | 2048 | 5,824,522 | 3.882611 | 10.078633 | 7.722308 | 2.001465 | 2.60 |
| 2 | 4096 | 20,037,642 | 19.193074 | 37.690443 | 34.222282 | 6.613885 | 1.96 |
<!-- END table:manual_scaling -->

### PINN scaling

Median of three repetitions, 100 full-batch epochs per repetition.
Each epoch presents 1,000 collocation points, 200 initial points and 200 points on each boundary.
athena and PyTorch use their own weight initialisation, so the final composite loss in `test_loss` is indicative only; this is a timing and throughput benchmark rather than a convergence comparison.
neural-fortran has no PINN implementation, so only athena and PyTorch are compared.

<!-- BEGIN table:pinn_scaling -->
| depth | width | params | athena (s) | pytorch cpu (s) | pytorch mps (s) | relative (pytorch cpu / athena) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 8 | 249 | 0.195107 | 0.182815 | 1.151207 | 0.94 |
| 4 | 16 | 881 | 0.229143 | 0.246193 | 1.209968 | 1.07 |
| 2 | 50 | 2,751 | 0.326676 | 0.256269 | 0.826540 | 0.78 |
| 4 | 32 | 3,297 | 0.353546 | 0.328751 | 1.257012 | 0.93 |
| 4 | 50 | 7,851 | 0.646154 | 0.505974 | 1.281231 | 0.78 |
| 4 | 64 | 12,737 | 0.675143 | 0.522001 | 1.283018 | 0.77 |
| 6 | 50 | 12,951 | 0.976271 | 0.705290 | 1.782472 | 0.72 |
| 8 | 50 | 18,051 | 1.303030 | 0.914199 | 2.272811 | 0.70 |
| 4 | 128 | 50,049 | 1.378355 | 1.065339 | 1.308772 | 0.77 |
<!-- END table:pinn_scaling -->

### Dense MNIST

One epoch, 1,562 steps, 79,510 parameters.

<!-- BEGIN table:dense_mnist -->
| library | params | train wall (s) | train CPU (s) | samples/s | test accuracy |
| --- | --- | --- | --- | --- | --- |
| athena | 79,510 | 0.1779 | 0.1779 | 280,904 | 0.9160 |
| neural-fortran | 79,510 | 1.0591 | 1.0588 | 47,195 | 0.8483 |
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
