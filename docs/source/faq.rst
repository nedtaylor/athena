.. _faq:

==========================
Frequently Asked Questions
==========================

Why are flang/ifx builds slower than gfortran?
----------------------------------------------

Check the actual optimisation flags first. The fpm release profile passes
``-O3 -funroll-loops`` to gfortran, but may pass no ``-O`` flag to flang or
ifx. Flang can therefore default to ``-O0``, and ifx to ``-O2``.

Pass explicit flags for benchmarking or release builds:

.. code-block:: bash

   fpm build --profile release --compiler flang --flag "-O3"
   fpm build --profile release --compiler ifx --flag "-O3 -xHost"

``--flag`` is used for both compilation and linking, so the optimisation and
OpenMP options reach every stage.

The CMake Release configuration passes ``-O3`` for flang, ``-O3 -xHost``
for ifx and ``-O3 -march=native`` for gfortran, so this is handled automatically if you use the CMake build system.

See the `diffstruc FAQ
<https://diffstruc.readthedocs.io/en/latest/faq.html#why-are-flang-ifx-builds-slower-than-gfortran>`_
for further detail, including stack-size errors, ``tanh`` performance and BLAS
guidance.
