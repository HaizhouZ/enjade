Installation
============

From the repository root, with a Python 3.13 environment active, run:

.. code-block:: bash

   python -m pip install '.[viewer]'

For headless simulation, run ``python -m pip install .`` instead.
Pip installs the build dependencies, compiles the GPU kernels and installs
EnJade in the active environment.

Requirements
------------

Use Linux with an NVIDIA GPU, CUDA Toolkit 13 or later (including nvcc),
a compatible C++ compiler and taskset. Put the compilers
on PATH and make their shared libraries available to the dynamic linker.
See docs/build.md for a separate Python 3.13 build interpreter when running
on Python 3.11 or 3.12.

Check your GPU
--------------

CMake detects the local GPU architecture automatically. If the build host
has no visible GPU or multiple architectures, select a target explicitly.
To check the compute capability of your GPU:

.. code-block:: bash

   nvidia-smi --query-gpu=name,compute_cap --format=csv

For a different target, specify the architecture during installation.
For example, for compute capability 8.6:

.. code-block:: bash

   python -m pip install '.[viewer]' -Ccmake.define.VERTEX_CUDA_ARCH=sm_86

Verify the installation
-----------------------

.. code-block:: bash

   python -c 'from enjade import ClothCfg, SceneCfg, Simulation; Simulation(SceneCfg(cloth={"sheet": ClothCfg()})).step()'

This advances a small cloth by one step without starting a browser.
Continue with :doc:`modeling` or :doc:`viewer`.
