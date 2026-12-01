# Athena vs neural-fortran benchmarks

Matched training-time comparisons between athena, neural-fortran and PyTorch.
The dense pairs use identical architectures, data and optimiser-step counts,
with 2:1 learning rates to match effective gradients. Timing covers the
training call only; app-level construction, data loading and evaluation are
excluded, but athena's internal input copy remains inside the timed call, so
its numbers are conservative.

The convolutional MNIST pair is the documented near-match: athena runs 1,563
ceil-based batches against neural-fortran's 1,562, at the same nominal learning
rate. The dense and scaling results use `OMP_NUM_THREADS=1`, the runners pin it
by default, and the CSV `threads` column records the actual count for every row.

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
```

Each runner exports `OMP_NUM_THREADS=1` by default. Set `OUTPUT` to append CSV
rows, for example:

```sh
OUTPUT=results/fortran.csv ./run_dense.sh
```

PyTorch equivalents:

```sh
./run_pytorch_cpu.sh
DEVICE=mps ./run_pytorch_gpu.sh
python3 pytorch_benchmarks.py all --device cpu --threads 4 \
  --output results/pytorch_cpu_4t.csv
```

## Tables and plots

Run the benchmarks with `OUTPUT=results/...` first; a fresh clone has no CSV
files. The published tables compare the two Fortran libraries; the PyTorch
scripts write rows to the same CSV, and the table tool adds
`pytorch <device> (s)` columns when those rows are present.

Print markdown tables from one or more result files:

```sh
python3 make_tables.py results/*.csv
```

Replace the marker-delimited tables in a README:

```sh
python3 make_tables.py results/*.csv --update README.md
```

Later rows override earlier rows for the same library and configuration, so
append order matters. Both the current 20-column CSV and the older 19-column
format are accepted. New 20-column rows must not be appended to an old
19-column file; write them to a new path. The table and plot scripts read
either format.

Plot parameters against throughput:

```sh
python3 plot_benchmarks.py results/*.csv --output results/benchmarks.png
```

## Results

Athena is up to 3.9x faster than neural-fortran for batched dense training
(1.6-3.9x at batch 32; the crossover is between batch 4 and 16 depending on
network size) and 2.8x faster on dense MNIST. Neural-fortran is about 2-5x
faster for batch-1 manual loops, with no crossover up to 20M parameters.

Observed on an Apple M2 Pro with gfortran 15.2. Dense and scaling results use
`OMP_NUM_THREADS=1`; the CSV `threads` column records the actual count.
Numbers are machine-specific.

### Dense scaling

Median of three repetitions, 256 steps per repetition.

<!-- BEGIN table:dense_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- |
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
<!-- END table:dense_scaling -->

### Batch-size scaling

Median of three repetitions, 8,192 sample presentations per point.

<!-- BEGIN table:batch_scaling -->
| depth | width | params | batch | steps | athena (s) | neural-fortran (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 16 | 13,002 | 1 | 8,192 | 0.255590 | 0.076748 | 0.300 |
| 2 | 16 | 13,002 | 2 | 4,096 | 0.189500 | 0.052384 | 0.276 |
| 2 | 16 | 13,002 | 4 | 2,048 | 0.086587 | 0.043619 | 0.504 |
| 2 | 16 | 13,002 | 8 | 1,024 | 0.050073 | 0.036666 | 0.732 |
| 2 | 16 | 13,002 | 16 | 512 | 0.030847 | 0.033737 | 1.094 |
| 2 | 16 | 13,002 | 32 | 256 | 0.020260 | 0.032411 | 1.600 |
| 2 | 128 | 118,282 | 1 | 8,192 | 1.725456 | 0.614814 | 0.356 |
| 2 | 128 | 118,282 | 2 | 4,096 | 0.879469 | 0.436357 | 0.496 |
| 2 | 128 | 118,282 | 4 | 2,048 | 0.452686 | 0.337946 | 0.747 |
| 2 | 128 | 118,282 | 8 | 1,024 | 0.237771 | 0.291693 | 1.227 |
| 2 | 128 | 118,282 | 16 | 512 | 0.131930 | 0.269203 | 2.040 |
| 2 | 128 | 118,282 | 32 | 256 | 0.079495 | 0.256768 | 3.230 |
| 2 | 1024 | 1,863,690 | 1 | 8,192 | 26.023182 | 9.921680 | 0.381 |
| 2 | 1024 | 1,863,690 | 2 | 4,096 | 13.997858 | 6.720265 | 0.480 |
| 2 | 1024 | 1,863,690 | 4 | 2,048 | 6.823483 | 5.210650 | 0.764 |
| 2 | 1024 | 1,863,690 | 8 | 1,024 | 3.517273 | 4.463307 | 1.269 |
| 2 | 1024 | 1,863,690 | 16 | 512 | 1.801628 | 4.099336 | 2.275 |
| 2 | 1024 | 1,863,690 | 32 | 256 | 1.004614 | 3.891390 | 3.874 |
| 8 | 128 | 217,354 | 1 | 8,192 | 3.185268 | 1.140560 | 0.358 |
| 8 | 128 | 217,354 | 2 | 4,096 | 1.654027 | 0.808449 | 0.489 |
| 8 | 128 | 217,354 | 4 | 2,048 | 0.862135 | 0.642640 | 0.745 |
| 8 | 128 | 217,354 | 8 | 1,024 | 0.460265 | 0.558870 | 1.214 |
| 8 | 128 | 217,354 | 16 | 512 | 0.262128 | 0.516947 | 1.972 |
| 8 | 128 | 217,354 | 32 | 256 | 0.161631 | 0.495677 | 3.067 |
<!-- END table:batch_scaling -->

### Manual-loop scaling (batch 1)

Median of three repetitions, 2,048 steps per repetition.

<!-- BEGIN table:manual_scaling -->
| depth | width | params | athena (s) | neural-fortran (s) | relative (nf / athena) |
| --- | --- | --- | --- | --- | --- |
| 2 | 1 | 807 | 0.018980 | 0.004397 | 0.23 |
| 2 | 2 | 1,606 | 0.024492 | 0.004510 | 0.18 |
| 2 | 4 | 3,210 | 0.028067 | 0.006017 | 0.21 |
| 2 | 8 | 6,442 | 0.038830 | 0.010096 | 0.26 |
| 2 | 16 | 13,002 | 0.060863 | 0.019523 | 0.32 |
| 2 | 32 | 26,506 | 0.125309 | 0.037666 | 0.30 |
| 2 | 64 | 55,050 | 0.241264 | 0.075206 | 0.31 |
| 2 | 128 | 118,282 | 0.464201 | 0.156090 | 0.34 |
| 2 | 256 | 269,322 | 0.946611 | 0.352133 | 0.37 |
| 2 | 512 | 669,706 | 2.328028 | 0.919010 | 0.39 |
| 2 | 1024 | 1,863,690 | 7.011346 | 2.820743 | 0.40 |
| 1 | 128 | 101,770 | 0.376882 | 0.132785 | 0.35 |
| 4 | 128 | 151,306 | 0.558557 | 0.199326 | 0.36 |
| 8 | 128 | 217,354 | 0.812263 | 0.289922 | 0.36 |
| 2 | 2048 | 5,824,522 | 23.002250 | 11.829964 | 0.51 |
| 2 | 4096 | 20,037,642 | 83.827212 | 41.096678 | 0.49 |
<!-- END table:manual_scaling -->

### Dense MNIST

One epoch, 1,562 steps, 79,510 parameters.

<!-- BEGIN table:dense_mnist -->
| library | params | train wall (s) | train CPU (s) | samples/s | test accuracy |
| --- | --- | --- | --- | --- | --- |
| athena | 79,510 | 0.3817 | 0.3799 | 130,968 | 0.9160 |
| neural-fortran | 79,510 | 1.0679 | 1.0657 | 46,806 | 0.8483 |
<!-- END table:dense_mnist -->

### Convolutional MNIST

One epoch; athena processes a final 16-row batch.

<!-- BEGIN table:mnist -->
| library | params | train (s) | test accuracy |
| --- | --- | --- | --- |
| athena | 542,230 | 5.596 | 0.7791 |
| neural-fortran | 542,230 | 58.1 | 0.3468 |
<!-- END table:mnist -->

### Simple function

One 501-step pass.

<!-- BEGIN table:simple -->
| library | wall (s) | CPU (s) | final MSE |
| --- | --- | --- | --- |
| athena | 0.00295 | 0.00277 | 2.78e-15 |
| neural-fortran | 0.000862 | 0.000864 | 1.3e-13 |
<!-- END table:simple -->

### Sine function

100,001 iterations.

<!-- BEGIN table:sine -->
| library | train wall (s) | train CPU (s) | test MSE |
| --- | --- | --- | --- |
| athena | 0.425 | 0.425 | 0.00373 |
| neural-fortran | 0.0654 | 0.0654 | 0.00421 |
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
- `src/bench_output.f90` is a small self-contained CSV writer, not derived from
  csv-fortran; it exists to support blank sentinel fields and empty-file header
  handling. Using csv-fortran would add a dependency while still requiring
  sentinel-to-blank and empty-file header handling, so the net saving is small.
