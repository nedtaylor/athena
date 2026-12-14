# athena examples

The programs here are built alongside the library and demonstrate athena's
layers, training workflows and IO. See the [top-level README](../README.md) for
library installation. Sources live in each example's `src/`; examples built with
make write binaries to `bin/` and module/object files to `obj/`.

## MNIST dataset

The `mnist_*` examples need the text-format
[MNIST dataset](https://github.com/halimb/MNIST-txt/tree/master) (original:
http://yann.lecun.com/exdb/mnist/). It is expected at `../MNIST-txt` relative to
the example source directory by default; edit `dataset_dir` in the relevant
`example/mnist*/test_job.in` to change it:

```
dataset_dir = "../MNIST-txt"
```

## Running with fpm

From the repository root, list the examples and run one:

```bash
fpm run --example --list
fpm run --example <name> --profile release
```

The `wandb_*` examples need the W&B environment and feature:

```bash
source tools/setup_wf_env.sh
fpm run --example wandb_sine --features wandb
```

## Running manually with make

From an example directory (for example `example/mnist`), build the library with
OpenMP and then the example, and run it from the repository root:

```bash
make lib-openmp [FC=FORTRAN-COMPILER]
make optim mp
cd ../.. && ./example/<name>/bin/<name>
```

`make optomp` is a shortcut for both build steps. `make lib-openmp` builds the
library with `--build-dir build/openmp`.

## Threading

`OMP_NUM_THREADS` takes precedence over the `num_threads` value in an example's
`test_job.in`. The `pinn_burgers` example also reads `PINN_N_F`, `PINN_N_0`,
`PINN_N_B` and `PINN_EPOCHS` from the environment. diffstruc parallelises work
only above 262144 elements, so scaling needs larger problem sizes; see
[../benchmark/athena_threads](../benchmark/athena_threads) for the full sweep
and observed scaling.

## Available examples

**Dense and convolutional:** [simple](simple/) (function approximation), [sine](sine/) (sine approximation), [mnist](mnist/) (CNN digit classification), [mnist_3D](mnist_3D/) (3D convolutions), [mnist_addit](mnist_addit/) (multi-input), [mnist_bn](mnist_bn/) (batch normalisation), [mnist_drop](mnist_drop/) (DropBlock)

**Attention:** [attention_sequence](attention_sequence/) (self-attention)

**Custom IO:** [custom_layer_io](custom_layer_io/) (custom layer IO), [two_input_io](two_input_io/) (two-input layer IO), [checkpoint](checkpoint/) (state round-trips).

**Non-sequential:**
[resnet](resnet/) (residual network), [resnet_block](resnet_block/) (residual block), [adam_benchmark](adam_benchmark/) (Adam CSV benchmark), [custom_forward](custom_forward/) (custom forward/loss), [moe_router](moe_router/) (mixture of experts)

**Graph:** [msgpass_chemical](msgpass_chemical/) (molecular properties), [msgpass_euler](msgpass_euler/) (Euler equations), [gno_regression](gno_regression/) (graph neural operator), [inverse_design_graph](inverse_design_graph/) (graph inverse design).

**PINN:** [pinn_burgers](pinn_burgers/) (1D Burgers equation), [pinn_chemical](pinn_chemical/) (molecular energy and forces).

**Neural operator:** [ono_heat](ono_heat/) (orthogonal operator, heat equation), [ono_attention_heat](ono_attention_heat/) (orthogonal attention, heat equation), [lno_heat](lno_heat/) (Laplace operator, heat equation), [lno_rollout](lno_rollout/) (autoregressive rollout).

**Inverse design:** [inverse_design](inverse_design/) (find an input for a target output).

**IO and ONNX:** [onnx](onnx/) (export/import), [onnx_gnn](onnx_gnn/) (Kipf GNN round-trip), [onnx_nop](onnx_nop/) (neural operator round-trip).

**RNN:** [rnn_timeseries](rnn_timeseries/) (time-series prediction).

**Weights & Biases:** [wandb_sine](wandb_sine/) (manual logging), [wandb_network_sine](wandb_network_sine/) (automatic logging), [wandb_sweep](wandb_sweep/) (hyperparameter sweep), [wandb_pinn_burgers](wandb_pinn_burgers/) (PINN Burgers with wandb).
