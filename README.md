[![MIT workflow](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/license/mit/ "View MIT license")
[![Latest Release](https://img.shields.io/github/v/release/nedtaylor/athena?sort=semver)](https://github.com/nedtaylor/athena/releases "View on GitHub")
[![status](https://joss.theoj.org/papers/7806cc51a998f872034abfe0bb24bc24/status.svg)](https://joss.theoj.org/papers/7806cc51a998f872034abfe0bb24bc24)
[![Documentation Status](https://readthedocs.org/projects/athena/badge/?version=latest)](https://athena-fortran.readthedocs.io/en/latest/?badge=latest "athena ReadTheDocs")
[![Build tools](https://img.shields.io/badge/build%20tools-fpm%20%C2%B7%20cmake%20%C2%B7%20spack-2787ad)](#build-tools)
[![Compilers](https://img.shields.io/badge/compilers-gfortran%20%C2%B7%20ifx%20%C2%B7%20flang-2ea44f)](#compilers)
[![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/nedtaylor/fd7c07c046ecc92d92eaf7bdcb78c4b5/raw/athena_coverage_main.json)](https://nedtaylor.github.io/athena/ "View coverage report")

# athena

ATHENA (Adaptive Training for High Efficiency Neural network Applications) is a Fortran library for developing, training, and deploying neural networks.

> **_NOTE:_**
Starting with version 2.0.0, release tags follow the `vX.Y.Z` convention for consistency across projects such as diffstruc and graphstruc.
Internal version numbers remain `X.Y.Z`.

## Capabilities

Core focus:

- __Extensibility without core modification__ — layers, activations, optimisers, and loss functions are defined through abstract interfaces, so new functionality is added via external modules rather than by editing the core codebase.
- __Scientific ML architectures__ — graph neural networks, physics-informed neural networks, neural operators, and inverse design.
- __Graph-structured data and automatic differentiation__ — native support for graph data and built-in autodiff, enabling custom computational graphs and training procedures without external tooling.
- __End-to-end workflows in Fortran__ — no cross-language integration layers, suited to large-scale codes in materials science, plasma physics, and computational fluid dynamics.

**Why does athena exist?** Machine learning is increasingly used in scientific computing, but Python-based frameworks require wrappers or separate pipelines when integrated with large Fortran simulation codes. Fortran libraries such as [neural-fortran](https://github.com/modern-fortran/neural-fortran) [(Curcic, 2019)](#references) and [Fiats](https://github.com/BerkeleyLab/fiats) [(Rouson, 2025)](#references) exist and provide efficient core functionality, but they focus on standard architectures. athena's focus is on extensibility and experimental scientific ML architectures.

### References
- Curcic, M. (2019). A parallel fortran framework for neural networks and deep learning. SIGPLAN Fortran Forum, 38(1), 4–21. https://doi.org/10.1145/3323057.3323059
- Rouson et al., (2025). Fiats: Functional inference and training for surrogates. Journal of Open Source Software, 10(116), 8785, https://doi.org/10.21105/joss.08785


## Documentation

athena is distributed with the following directories:

| Directory | Description |
|---|---|
|  _docs/_    |  Compilable documentation |
|  _example/_ |  A set of example programs utilising the athena library |
|  _src/_ |      Source code  |
|  _tools/_ |    Repo maintenance scripts |
|  _test/_  |    A set of test programs to check functionality of the library works after compilation |


Tutorials and documentation are provided on the [docs](http://athena-fortran.readthedocs.io/) website.

Refer to the [API Documentation section](#api-documentation) later in this document to see how to access the API-specific documentation.

## Setup

The athena library can be obtained from the git repository. Use the following commands to get started:

```bash
git clone https://github.com/nedtaylor/athena.git
cd athena
```

### Dependencies

<a id="build-tools"></a>
The library has the following dependencies:
- A Fortran compiler (compatible with Fortran 2018 or later)
- [fpm](https://github.com/fortran-lang/fpm) (>= 0.13.0), [CMake](https://cmake.org), or [Spack](https://github.com/spack/spack) for building the library
- The [coreutils](https://github.com/coreutils/coreutils) Fortran library (basic utilities)
- The [graphstruc](https://github.com/nedtaylor/graphstruc) Fortran library (for handling graph structures through derived types)
- The [diffstruc](https://github.com/nedtaylor/diffstruc) Fortran library (for automatic differentiation capabilities)

<a id="compilers"></a>
The library has been developed and tested using the following compilers:
- [gfortran](https://gcc.gnu.org/) (gcc 16.2.0, 15.2.0, 14.3.0)
- [ifx](https://www.intel.com/content/www/us/en/developer/tools/oneapi/fortran-compiler.html) (IntelLLVM 2026.2.0, 2026.1.1, 2025.3.2)
- [flang](https://flang.llvm.org/) (Flang 23.1.7, 22.1.1)

> **_NOTE:_**
athena is known to be incompatible with all versions of the gfortran compiler below `14.3.0` due an error with order of calling of overloaded `final` procedures of derived types.

### Building with fpm

The library is set up to work with the Fortran Package Manager (fpm).

Run the following command in the repository main directory:

```bash
fpm build --profile release
```

The release profile may not pass an <code>-O</code> flag to flang or ifx, so add an explicit one for those compilers:

```bash
fpm build --profile release --compiler flang --flag "-O3"
fpm build --profile release --compiler ifx --flag "-O3 -xHost"
```

<code>--flag</code> applies to both compilation and linking, so optimisation and OpenMP options reach every stage.
flang/ifx users should append the appropriate <code>--flag</code> to build, run and test commands.

For a threaded build:

```bash
fpm build --profile release --flag "-O3 -fopenmp"
```

With a path dependency, add `--build-dir build/openmp` (or use the examples'
`make lib-openmp` target) so `../diffstruc` is rebuilt with the same flags.

#### Thread configuration

OpenMP threads both diffstruc's kernels and athena's convolution/bias loops; `configure_threads` installs the diffstruc context and applies the thread count, with precedence `OMP_NUM_THREADS`, then the example's configured `num_threads`, then the runtime maximum. `diffstruc` parallelises only work above 262144 elements, and checks use a relative tolerance rather than bitwise equality. See [benchmark/athena_threads](benchmark/athena_threads) for the full sweep and observed scaling.

To build with the built-in Weights & Biases integration enabled, use the `wandb` feature:

```bash
source tools/setup_wf_env.sh
fpm build --features wandb
```

#### Testing with fpm

To check whether ATHENA has installed correctly and that the compilation works as expected, the following command can be run:

```bash
fpm test --profile release
```

This runs a set of test programs (found within the test/ directory) to ensure the expected output occurs when layers and networks are set up.

### Building with cmake

Run the following commands in the directory containing _CMakeLists.txt_:

```bash
mkdir build
cd build
cmake [-DCMAKE_BUILD_TYPE="Release"] [-DATHENA_USE_OPENMP=ON] ..
make install
```

`ATHENA_USE_OPENMP` and `ATHENA_USE_BLAS` default to `ON` and are used when the
corresponding libraries are available. If BLAS or OpenMP Fortran support cannot
be found, CMake falls back to generic/serial kernels and prints a warning
instead of failing configuration. Deterministic blocked reductions are always
enabled; pass `-DATHENA_USE_OPENMP=OFF -DATHENA_USE_BLAS=OFF` to disable both
explicitly.

This will build the library in the build/ directory. All library files will then be found in:

```bash
${HOME}/.local/athena
```

Inside this directory, the following files will be generated:

```bash
include/athena.mod
lib/libathena.a
```

#### Testing with cmake

To check whether ATHENA has installed correctly and that the compilation works as expected, the following command can be run:

```bash
ctest
```

This runs a set of test programs (found within the test/ directory) to ensure the expected output occurs when layers and networks are set up.


### Building with Spack

The library can also be installed using the Spack package manager. This can be achieved by running the following commands in the main directory:

```bash
spack repo add .spack
spack install athena-fortran
```

Currently, Spack compilation requires manual download of athena.

> **_NOTE:_**
There already exists an `athena` package directly on Spack, be aware that these are not related.
This is why the package name for this library on Spack is `athena-fortran` instead of `athena`.




## Examples

The programs in [example/](example/) are built alongside the library and demonstrate the main athena capabilities. See [example/README.md](example/README.md) for build and run instructions, the manual `make` workflow and per-example notes.

The `mnist_*` examples require the text-format [MNIST dataset](https://github.com/halimb/MNIST-txt/tree/master) (original: http://yann.lecun.com/exdb/mnist/), expected at `../MNIST-txt` relative to the example directory by default. Set `dataset_dir` in the relevant `example/mnist*/test_job.in` to change it.

To list the available examples:

```bash
fpm run --example --list
```

Run one with `fpm run --example <name> --profile release`; the `wandb` examples also need `--features wandb`.

## Weights and Biases (wandb) integration

athena provides optional integration with the Weights and Biases (wandb) machine learning platform through a separate library called [wandb-fortran](https://github.com/nedtaylor/wandb-fortran).

This integration is opt-in:

- fpm (>=0.13.0): build/run with <code>--features wandb</code>
- cmake: use <code>-DATHENA_WANDB_SUPPORT=ON</code> (or <code>-DATHENA_ENABLE_WANDB=ON</code>)

The `network_type` derived type in athena has an extended type called `wandb_network_type` that provides additional procedures for logging to wandb by default inside the `train` procedure. To use this, simply declare a `wandb_network_type` variable instead of a `network_type` variable, and the library will handle the rest.

For more control over the logging, and access to sweeps for hyperparameter optimisation, the `wandb-fortran` library can be used directly.
This library provides a Fortran API for logging to wandb, and can be used in conjunction with the athena library (or any other Fortran library) to log custom metrics, hyperparameters, and more.

Examples of how to use the `wandb-fortran` library for athena can be found in the following examples:

- [example/wandb_network_sine](example/wandb_network_sine)
- [example/wandb_sweep](example/wandb_sweep)
- [example/wandb_pinn_burgers](example/wandb_pinn_burgers)

Documentation for the `wandb-fortran` library can be found on the [docs](https://wandb-fortran.readthedocs.io/) website.


## Benchmarks

The matched training-time comparison against neural-fortran and PyTorch is in [benchmark/athena_comparison](benchmark/athena_comparison).
The dedicated `OMP_NUM_THREADS` sweep, including the kernel-vs-application scaling contrast, is in [benchmark/athena_threads](benchmark/athena_threads).
On single-threaded published runs on an Apple M2 Pro with gfortran 15.2 and `OMP_NUM_THREADS=1`, athena was 6.0x faster than neural-fortran on dense MNIST and up to 27.7x faster for batched dense training,
while neural-fortran was faster only for small batch-1 manual loops (the crossover is around 26K parameters).
The benchmark README gives the protocol, CSV output schema and table/plot regeneration commands.


## API documentation

API documentation can be generated using FORD (Fortran Documenter).
To do so, follow the installation guide on the [FORD website](https://forddocs.readthedocs.io/en/stable/) to ensure FORD is installed.
Once FORD is installed, run the following command in the root directory of the git repository:

```bash
ford ford.md
```

## How-to

To call/reference the athena library in a program, include the following use statement at the beginning of the necessary Fortran file:


```fortran
  use athena
```
During compilation, include the following flags in the compilation (gfortran) command:

```bash
-I${HOME}/.local/athena/include -L${HOME}/.local/athena/lib -lathena
```



## Contributing
Please note that this project adheres to the [Contributing Guide](CONTRIBUTING.md). If you want to contribute to this project, please first read through the guide. If you have any questions, please either discuss them in [issues](https://github.com/nedtaylor/athena/issues), or contact [Ned Taylor](mailto:n.t.taylor@exeter.ac.uk?subject=ATHENA%20-%20contribution%20request).


## License
This work is licensed under an [MIT license](https://opensource.org/license/mit/).

## Code Coverage
Automated reporting on unit test code coverage in the README is achieved through utilising the [cmake-modules](https://github.com/rpavlik/cmake-modules) and [dynamic-badges-action](https://github.com/Schneegans/dynamic-badges-action?tab=readme-ov-file) projects.

