# Building EnJade

Follow the [installation guide](sphinx/install.rst) to install directly from source. Build on Linux with Python 3.13, CUDA Toolkit 13+, a compatible C++ compiler, Clang 22+, CMake 3.27+, Ninja and taskset. The runtime targets Python 3.12–3.13. The build pins NVIDIA CUTLASS DSL 4.6.1.

## Local development

Run from the repository root. The interpreter given to CMake must be able to import CuTe DSL. Use a fresh CMake build directory when changing interpreters or GPU targets.

```sh
python3.13 -m venv .build-env
.build-env/bin/python -m pip install -r requirements-kernel.txt
cmake -S . -B build/cmake -G Ninja \
    -DPython_EXECUTABLE="$PWD/.build-env/bin/python" \
    -DVERTEX_CLANGXX="$(command -v clang++-22)"
cmake --build build/cmake --parallel 3
```

CMake checks host types before kernel discovery. Every default build runs
[host contracts](contracts/architecture.md#host-interfaces) before native compilation,
including builds with no source changes. Invalid typed bindings, multiple PCG
dispatch sites, resource ownership violations and unconfirmed CrossHair
postconditions stop the build. Tach also checks the [ownership graph](contracts/ownership.mmd)
and each AOT group's import visibility, including type-only imports. Each
`kernel.py` package must pass kCuteDSL lint and strict audit.

Run `cmake --build build/cmake --target kcutedsl_check` for the full migration
check. It covers the expanded kernels and host modules. Install the pinned build tools from `requirements-kernel.txt`.
Prebuilt wheels use kCuteDSL host contracts at runtime.

CMake schedules three jobs and pins code generators to individual logical CPUs. The default output directories are `build/native/artifacts` and `build/native/pcg_artifacts`. CMake links the Hybrid DAT kernels ahead of time. Checkout builds also produce `build/native/unit_probes.so` for pytest. Cloth FB variants and Hybrid DAT use the same kernel inventory and build target as other contact kernels.

The CuTe DSL build includes MPM, ST-FLIP, Cosserat rods,
contact scheduling, history remapping, environment reset and
multihop factor setup in the main AOT manifest. If you configure CMake with
`-DVERTEX_NATIVE_DIR=/absolute/path`, export the same `VERTEX_NATIVE_DIR`
when running Python to load the matching AOT artifacts.
Without an override, a checkout uses `build/native`. Wheels install the
CuTe kernel manifest under `enjade/backend/aot/artifacts` and the support libraries
under `enjade/backend/aot/pcg_artifacts`.

## Operator declarations

Edit `kernel.py.in`. CMake regenerates `kernel.py` before module discovery and the
kCuteDSL checks. For standalone checks, run `python scripts/generate_kernels.py`
first. Commit the template. The generated Python module is a local build product.

Declare each tensor once in the template's `launch` parameters. For example,
`x: Read("float32", DYNAMIC_2D)` describes a read-only strided matrix.
Use `Write` or `ReadWrite` for mutable arguments. A tuple of named `SymDim`
objects retains compact layout constraints. Use `align=` for nonstandard alignment,
`addressable=True` for iterator access and `enabled=` for a compile-time optional
operand. Keep scalar types and the final explicit stream in the parameter list.

The generator expands `aot_name` into the native AOT signature. For dependent
shapes, keep the signature method and use `tensors=...` in its `AotSpec`.
Within `launch`, `views.x` expands to the matching capability view. Pass
`*operands` when the kernel takes the launch parameters in order, excluding
`self` and the stream. Keep custom bindings, launch geometry, device kernels
and numerical code explicit. Use the generated module for diagnostics.

## Packaging with a separate toolchain

If the packaging interpreter differs from the build interpreter, install the build requirements from pyproject.toml in the packaging environment. Set the Python 3.13 executable explicitly.

```sh
python -m pip install . --no-build-isolation \
    -Ccmake.define.Python_EXECUTABLE="$PWD/.build-env/bin/python" \
    -Ccmake.define.VERTEX_CLANGXX=/path/to/clang++-22
```

Use the target GPU's exact architecture. The wheel filename does not distinguish architectures. Keep different builds in separate directories. The installer validates manifests and file hashes. Optional low-frequency correction also needs cuBLAS and cuSOLVER.

## Verify the installed package

Install EnJade into a fresh virtual environment, then run this from the repository root with that environment active.

```sh
repo="$PWD"
(cd /tmp && env -u PYTHONPATH -u VERTEX_NATIVE_DIR -u VERTEX_KERNEL_LIBRARY python -m pytest -c /dev/null "$repo/release/test_installed.py")
```

This checks package isolation, single and multiple worlds, and reset/replay. Run the unit suite from the checkout with `python -m pytest`. The suite rejects runtime CuTe compilation.
The global CCD comparison cases in the scheduler and runtime ownership suites
also require the optional libuipc checkout and headers described in
[the configuration guide](sphinx/configuration.rst). Configure their locations
with `VERTEX_LIBUIPC_SOURCE` and `VERTEX_LIBUIPC_DEPS` and run
`cmake --build build/cmake --target enjade_libuipc_accd` before those tests.
The standard wheel excludes this external comparison library.
GPU performance measurements require [explicit opt-in](contracts/architecture.md#local-gpu-acceptance) with `--perf`. Physical validation uses the [contact fixtures](../experiments/contact/README.md) separately.

## Kernel authors

Declare structural variants with the local variants decorator and expose aot_exports and aot_arguments. Keep scene dimensions, time step and material parameters as runtime inputs. Regenerate the bindings and manifest through CMake whenever the export inventory changes.
