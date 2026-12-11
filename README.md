[![MIT workflow](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/license/mit/ "View MIT license")
[![Latest Release](https://img.shields.io/github/v/release/nedtaylor/athena?sort=semver)](https://github.com/nedtaylor/athena/releases "View on GitHub")
[![status](https://joss.theoj.org/papers/7806cc51a998f872034abfe0bb24bc24/status.svg)](https://joss.theoj.org/papers/7806cc51a998f872034abfe0bb24bc24)
[![Documentation Status](https://readthedocs.org/projects/athena/badge/?version=latest)](https://athena-fortran.readthedocs.io/en/latest/?badge=latest "athena ReadTheDocs")
[![FPM](https://img.shields.io/badge/fpm-0.13--0.14-purple)](https://github.com/fortran-lang/fpm "View Fortran Package Manager")
[![CMAKE](https://img.shields.io/badge/cmake-3.17--4.1-red)](https://github.com/Kitware/CMake/releases/ "View cmake")
[![GCC compatibility](https://img.shields.io/badge/gcc-15--16-green)](https://gcc.gnu.org/gcc-13/ "View GCC")
[![Flang](https://img.shields.io/badge/flang-22--23-14576f)](https://flang.llvm.org/ "View Flang")
[![GCC compatibility](https://img.shields.io/badge/ifx-2025--2026-06244d)](https://gcc.gnu.org/gcc-13/ "View ifx")
[![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/nedtaylor/fd7c07c046ecc92d92eaf7bdcb78c4b5/raw/athena_coverage_main.json)](https://nedtaylor.github.io/athena/ "View coverage report")
<!-- [![Downloads](https://img.shields.io/github/downloads/nedtaylor/athena/total)](https://github.com/nedtaylor/athena/releases "View on GitHub") -->

# athena

by Ned Thaddeus Taylor

ATHENA (Adaptive Training for High Efficiency Neural network Applications) is a Fortran library for developing, training, and deploying neural networks.

> **_NOTE:_**
Starting with version 2.0.0, release tags follow the `vX.Y.Z` convention for consistency across projects such as diffstruc and graphstruc.
Internal version numbers remain `X.Y.Z`.

## Statement of need

The increasing use of machine learning in scientific computing has created demand for tools that integrate naturally with established simulation codes.
While Python-based frameworks dominate the machine learning ecosystem, their use within large-scale Fortran codes typically requires wrappers, inter-language interfaces, or separate training pipelines, adding complexity and maintenance overhead.

Existing Fortran machine learning libraries such as [neural-fortran](https://github.com/modern-fortran/neural-fortran) [(Curcic, 2019)](#references) and [Fiats](https://github.com/BerkeleyLab/fiats) [(Rouson, 2025)](#references) provide efficient implementations of core neural network functionality for high-performance computing, but are generally focused on standard architectures and offer more limited support for the broader range of models used in scientific machine learning.

athena addresses this by providing a fully extensible framework for building, training, and deploying modern neural networks directly in Fortran.
In particular, it supports a range of approaches that are becoming central in scientific applications, including:

- Graph neural networks for atomistic systems and structured data
- Physics-informed neural networks for solving partial differential equations
- Neural operators for learning mappings between functional spaces
- Inverse design methods for optimising inputs to achieve target outputs

The library is designed around abstract interfaces for core components—including layers, activations, optimisers, and loss functions—allowing new functionality to be added via external modules without modifying the core codebase, in line with SOLID design principles.
It also provides native support for graph-structured data and integrates automatic differentiation within the framework, enabling flexible definition of custom computational graphs and training procedures without reliance on external tooling.

By enabling end-to-end machine learning workflows in Fortran, athena removes the need for cross-language integration layers and is particularly suited to existing large-scale simulation codes in materials science, plasma physics, and computational fluid dynamics.


### References
- Curcic, M. (2019). A parallel fortran framework for neural networks and deep learning. SIGPLAN Fortran Forum, 38(1), 4–21. https://doi.org/10.1145/3323057.3323059
- Rouson et al., (2025). Fiats: Functional inference and training for surrogates. Journal of Open Source Software, 10(116), 8785, https://doi.org/10.21105/joss.08785


Documentation
-----

athena is distributed with the following directories:

| Directory | Description |
|---|---|
|  _docs/_    |  Compilable documentation |
|  _example/_ |  A set of example programs utilising the athena library |
|  _src/_ |      Source code  |
|  _tools/_ |    Environment setup script for Weights \& Biases and GitHub Action scripts for CI |
|  _test/_  |    A set of test programs to check functionality of the library works after compilation |


Tutorials and documentation are provided on the [docs](http://athena-fortran.readthedocs.io/) website.

Refer to the [API Documentation section](#api-documentation) later in this document to see how to access the API-specific documentation.

> **_NOTE:_**
The [wiki](https://github.com/nedtaylor/athena/wiki) still exists, but is outdated, no longer being updated, and will be deprecated in the future.

Setup
-----

The athena library can be obtained from the git repository. Use the following commands to get started:

```bash
git clone https://github.com/nedtaylor/athena.git
cd athena
```

### Dependencies

The library has the following dependencies:
- A Fortran compiler (compatible with Fortran 2018 or later)
- [fpm](https://github.com/fortran-lang/fpm) (>= 0.13.0), [CMake](https://cmake.org), or [Spack](https://github.com/spack/spack) for building the library
- The [coreutils](https://github.com/coreutils/coreutils) Fortran library (basic utilities)
- The [graphstruc](https://github.com/nedtaylor/graphstruc) Fortran library (for handing graph structures through derived types)
- The [diffstruc](https://github.com/nedtaylor/diffstruc) Fortran library (for automatic differentiation capabilities)

The library has been developed and tested using the following compilers:
- gfortran -- gcc 15.2.0
- gfortran -- gcc 16.2.0
- gfortran -- gcc 14.3.0
- ifx -- IntelLLVM 2026.2.0
- ifx -- IntelLLVM 2025.3.2
- flang -- Flang 22.1.1
- flang -- Flang 23.1.7

> **_NOTE:_**
athena is known to be incompatible with all versions of the gfortran compiler below `14.3.0` due an error with order of calling of overloaded `final` procedures of derived types.

### Building with fpm

The library is set up to work with the Fortran Package Manager (fpm).

Run the following command in the repository main directory:

```bash
fpm build --profile release
```

The release profile may not pass an `-O` flag to flang or ifx, so add an
explicit one for those compilers:

```bash
fpm build --profile release --compiler flang --flag "-O3"
fpm build --profile release --compiler ifx --flag "-O3 -xHost"
```

`--flag` applies to both compilation and linking, so optimisation and OpenMP options reach every stage.
flang/ifx users should append the appropriate `--flag` to build, run and test commands.

athena is set up to use diffstruc's deterministic blocked reductions (i.e. the same blocked order for operations like summations regardless of the number of threads, so the results are consistent across different thread counts).
OpenMP is what threads them; without `-fopenmp` the same blocked order is used but runs serially.
For the threaded build pass the OpenMP flags:

```bash
fpm build --profile release --flag "-O3 -fopenmp"
```

With a path dependency, add `--build-dir build/openmp` (or use the examples'
`make lib-openmp` target) so `../diffstruc` is rebuilt with the same flags
instead of reusing a cached non-OpenMP build.

#### Thread configuration

When OpenMP is enabled, diffstruc's kernels and athena's convolution/bias loops
are both threaded. `configure_threads(config_threads, ctx, nthreads)` installs an
explicit diffstruc context and applies `omp_set_num_threads`, so `get_num_threads`
and diffstruc's `team_size` agree. Kernels call `effective_threads`, which uses
the context count when one was requested and the runtime maximum otherwise;
coreutils' `get_env_int` parses the environment. Precedence is `OMP_NUM_THREADS`
(first entry of a comma list), the example's `num_threads` (MNIST reads it from
`test_job.in`), the runtime maximum, then 1.

`diffstruc` parallelises only work above 262144 elements
(`diffstruc__parallel_min_elems`), so the PINN default `N_f = 1000` stays
serial; use `PINN_N_F=8192` or larger. Threaded reductions may change summation
order, so checks use a 1e-5 relative tolerance (1e-6 absolute near zero) rather
than bitwise equality. The benchmark MNIST epoch reaches about 1.91x, while PINN
stays near 1.09x because serial forward-over-reverse traversal dominates. See
[benchmark/athena_threads](benchmark/athena_threads) for the full sweep.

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



Examples
-------
After the library has been installed, a set of example programs can be compiled and run to test the capabilities of athena on the MNIST dataset. Some of the examples can be run as-is, and do not require external databases. For those that require the MNIST (a set of 60,000 hand-written numbers for training and 10,000 for testing, 0-9) dataset (i.e. 'example/mnist_' directories ), the dataset must first be downloaded. The example program has been developed to accept a text-based format of the MNIST dataset. The .txt database that these examples have been developed for can be found here:
https://github.com/halimb/MNIST-txt/tree/master

The link to the original MNIST database is: http://yann.lecun.com/exdb/mnist/

> **_NOTE:_**
For the mnist examples, the MNIST dataset must be downloaded. By default, the database is expected to be found in the directory path ``../MNIST-txt``. However, this can be chaned by editing the following line in the ``example/mnist[_VAR]/test_job.in`` file to point to the desired path:

```
  dataset_dir = "../MNIST-txt"
```

#### Running examples using fpm

Using fpm, the examples are built alongside the library. To list all available examples, use:

```bash
fpm run --example --list
```

To run a particular example, execute the following command:

```bash
fpm run --example [NAME] --profile release
```

where [_NAME_] is the name of the example found in the list.

For built-in W&B examples (`wandb_sine`, `wandb_network_sine`, `wandb_sweep`, `wandb_pinn_burgers`), enable the `wandb` feature:

```bash
source tools/setup_wf_env.sh
fpm run --example wandb_sine --features wandb
```


#### Running examples manually

To compile and run the examples, run the following commands in the directory containing _CMakeLists.txt_:

```bash
cd example/mnist
make lib-openmp [FC=FORTRAN-COMPILER]
make optim mp
cd ../.. && ./example/mnist/bin/mnist
```

`make optomp` is a shortcut for `make lib-openmp` followed by
`make optim mp`. The MNIST example reads `example/mnist/test_job.in`, which sets
`num_threads = 8`; `OMP_NUM_THREADS` takes precedence. The PINN Burgers example
takes its thread count and problem size from the environment:

```bash
cd example/pinn_burgers
make lib-openmp [FC=FORTRAN-COMPILER]
make optim mp
cd ../.. && OMP_NUM_THREADS=8 PINN_N_F=8192 \
   ./example/pinn_burgers/bin/pinn_burgers
```

Available PINN overrides are `PINN_N_F` (default 1000), `PINN_N_0` and
`PINN_N_B` (default 200) and `PINN_EPOCHS` (default 100). Use `PINN_N_F=8192`
or larger, and note that measurable scaling needs the dominant reductions to
exceed diffstruc's 262144-element threshold.

The same examples can be run through fpm, which starts them from the repository
root. The dedicated build directory matches `make lib-openmp`:

```bash
OMP_NUM_THREADS=8 fpm run --example mnist --profile release \
   --flag "-O3 -fopenmp" --build-dir build/openmp
OMP_NUM_THREADS=8 PINN_N_F=8192 fpm run --example pinn_burgers --profile release \
   --flag "-O3 -fopenmp" --build-dir build/openmp
```

After the example program is compiled, the following directories will also exist:

| Directory | Description |
|---|---|
|  _example/mnist/bin/_  |     Contains binary executable |
|  _example/mnist/obj/_  |     Contains module/object files (non-linked binary files)|

The example will perform a train over the MNIST dataset. Once complete, it will print its weights and biases to file, and test the trained network on the training set. The output from this can then be compared to the file _expected_output_COMPILER.txt_.

### Weights and Biases (wandb) integration

athena provides optional integration with the Weights and Biases (wandb) machine learning platform through a separate library called [wandb-fortran](https://github.com/nedtaylor/wandb-fortran).

This integration is opt-in:

- fpm (>=0.13.0): build/run with `--features wandb`
- cmake: use `-DATHENA_WANDB_SUPPORT=ON` (or `-DATHENA_ENABLE_WANDB=ON`)

The `network_type` derived type in athena has an extended type called `wandb_network_type` that provides additional procedures for logging to wandb by default inside the `train` procedure. To use this, simply declare a `wandb_network_type` variable instead of a `network_type` variable, and the library will handle the rest.

For more control over the logging, and access to sweeps for hyperparameter optimisation, the `wandb-fortran` library can be used directly.
This library provides a Fortran API for logging to wandb, and can be used in conjunction with the athena library (or any other Fortran library) to log custom metrics, hyperparameters, and more.

Examples of how to use the `wandb-fortran` library for athena can be found in the following examples:

- [example/wandb_network_sine](example/wandb_network_sine)
- [example/wandb_sweep](example/wandb_sweep)
- [example/wandb_pinn_burgers](example/wandb_pinn_burgers)

Documentation for the `wandb-fortran` library can be found on the [docs](https://wandb-fortran.readthedocs.io/) website.


Benchmarks
----------
The matched training-time comparison against neural-fortran and PyTorch is in [benchmark/athena_comparison](benchmark/athena_comparison).
The dedicated `OMP_NUM_THREADS` sweep, including the kernel-vs-application scaling contrast, is in [benchmark/athena_threads](benchmark/athena_threads).
On single-threaded published runs on an Apple M2 Pro with gfortran 15.2 and `OMP_NUM_THREADS=1`, athena was 6.0x faster than neural-fortran on dense MNIST and up to 26.7x faster for batched dense training,
while neural-fortran was faster only for small batch-1 manual loops (the crossover is around 26K parameters).
The benchmark README gives the protocol, CSV output schema and table/plot regeneration commands.


API documentation
-----------------

API documentation can be generated using FORD (Fortran Documenter).
To do so, follow the installation guide on the [FORD website](https://forddocs.readthedocs.io/en/stable/) to ensure FORD is installed.
Once FORD is installed, run the following command in the root directory of the git repository:

```bash
ford ford.md
```

How-to
-------
To call/reference the athena library in a program, include the following use statement at the beginning of the necessary Fortran file:


```fortran
  use athena
```
During compilation, include the following flags in the compilation (gfortran) command:

```bash
-I${HOME}/.local/athena/include -L${HOME}/.local/athena/lib -lathena
```


Contributing
------------

Please note that this project adheres to the [Contributing Guide](CONTRIBUTING.md). If you want to contribute to this project, please first read through the guide. If you have any questions, please either discuss then in [issues](https://github.com/nedtaylor/athena/issues), or contact [Ned Taylor](mailto:n.t.taylor@exeter.ac.uk?subject=ATHENA%20-%20contribution%20request).


License
-------
This work is licensed under an [MIT license](https://opensource.org/license/mit/).

Code Coverage
-------------

Automated reporting on unit test code coverage in the README is achieved through utilising the [cmake-modules](https://github.com/rpavlik/cmake-modules) and [dynamic-badges-action](https://github.com/Schneegans/dynamic-badges-action?tab=readme-ov-file) projects.

## New Repository Location

This repository has been migrated from the University of Exeter GitLab to GitHub to facilitate community interaction and support.
The latest version, updates, and collaboration now take place on this GitHub repository.

**GitLab Repository (Archived):** https://git.exeter.ac.uk/hepplestone/athena

## Why the Migration?

It was decided that this project should be migrated to allow for better community support (i.e. allowing community users to raise issues). All information has been ported over where possible. Issues have not been migrated over, these can be found in the old repository. Releases prior to 1.2.0 have not been migrated over, but they can still be found as tags in this repository.

---

Files
-----

All files with the __sub_ suffix are the implementations of interfaces defined within the corresponding filename without the suffix.

Below is a non-exhaustive list of the files contained within the repository, and their descriptions. For a full list of files, refer to the repository.

|Source file | Description|
|-----------|------------|
|_src/athena.f90_                      | the module file that imports all necessary user-accessible procedures  |
|_src/athena/athena_accuracy.f90_            | accuracy calculation procedures |
|_src/athena/athena_activation.f90_          | generic node activation (aka transfer) setup  |
|_src/athena/athena_activation__[_NAME_]_.f90_   | [_NAME_] activation method  |
|_src/athena/athena_base_layer.f90_          | abstract layer construct type  |
|_src/athena/athena_clipper.f90_             | gradient clipping procedures |
|_src/athena/athena_container.f90_           | layer container construct for handling multiple layers in a network  |
|_src/athena/athena_diffstruc_extd.f90       | extensions of [diffstruc](https://github.com/nedtaylor/diffstruc) providing more automatic differentiation operations |
|_src/athena/athena__[_NAME_]__layer.f90_    | [_NAME_] layer-type  |
|_src/athena/athena_initialiser.f90_         | generic kernel (and bias) initialiser setup  |
|_src/athena/athena_initialiser__[_NAME_]_.f90_  | [_NAME_] kernel initialisation method  |
|_src/athena/athena_io_utils.f90_            | input/output printing procedures |
|_src/athena/athena_loss.f90_                | loss and corresponding derivatives calculation procedures |
|_src/athena/athena_lr_decay.f90_            | learning rate decay procedures |
|_src/athena/athena_metrics.f90_             | training convergence metric derived type and procedures  |
|_src/athena/athena_misc_ml.f90_             | miscellaneous machine learning procedures  |
|_src/athena/athena_misc_types.f90_          | neural network-associated derived types  |
|_srcs/lib/athena_network.f90_            | neural network derived type and procedures  |
|_src/athena/athena_normalisation.f90_       | data normalisation procedures  |
|_src/athena/athena_onnx.f90_                | procedures for interoperability with other neural network libraries |
|_src/athena/athena_optimiser.f90_           | learning optimisation derived type and procedures  |
|_src/athena/athena_random.f90_              | random number procedures  |
|_src/athena/athena_regulariser.f90_         | regularisation procedures  |
|_src/athena/athena_tools_infile.f90_        | tools to read input files  |
|_src/athena/athena_wandb.F90_               | optional integration with the Weights and Biases machine learning platform  |



| Additional file | Description |
|-----|------|
|_CHANGELOG_                        | human-readable athena codebase version history |
|_CMakeLists.txt_                   | the makefile used for compiling the library  |
|_CONTRIBUTING.md_                  | Guidelines for organisation of athena codebase |
|_ford.md_                          | [FORD](https://forddocs.readthedocs.io/en/stable/) compilation file |
|_fpm.toml_                         | [Fortran Package Manager (fpm)](https://github.com/fortran-lang/fpm) compilation file |
|_LICENSE_                          | licence of athena code |
|_README.md_                        | a readme file with a brief description of the code and files  |
|_cmake/CodeCoverage.cmake_         | [cmake-modules](https://github.com/rpavlik/cmake-modules) file to automate unit test coverage reporting|
|_cmake/CPM.cmake_              | [cmake-modules](https://gitlab.com/external-packages/cpm.cmake) file to automate git dependency management |
|_example/example_library_          | Utility library shared between the examples |
|_example/__[_NAME_]__/expected_output.txt_   | expected output from executing [_NAME_] example program  |
|_example/__[_NAME_]__/test_job.in_           | input file for [_NAME_] example program  |
|_example/__[_NAME_]__/src_                   | source directory for [_NAME_] example program  |
|_test/test__[_NAME_]_.f90_           | [_NAME_] test program to check library expected functionality |
|_tools/coverage_badge.py_          | script to extract code coverage percentage from GitHub Action |
