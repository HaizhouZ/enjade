# Building EnJade

Follow the [installation guide](sphinx/install.rst) to install directly from source. Build on Linux with Python 3.13, CUDA Toolkit 13+, a compatible C++ compiler, Clang 22+, CMake 3.27+, Ninja and taskset. The runtime targets Python 3.11+. The build pins NVIDIA CUTLASS DSL 4.6.1.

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

CMake schedules three jobs and pins code generators to individual logical CPUs. The default output directories are `build/native/artifacts` and `build/native/pcg_artifacts`. CMake links the Hybrid DAT kernels ahead of time. Checkout builds also produce `build/native/unit_probes.so` for pytest. To rebuild the cloth FB libraries under `build/native/hybrid_dat`, run `cmake --build build/cmake --target cloth_fb_kernels -j1`.

The CUDA modules `cohesion`, `rod`, `stflip` and `mpm_grid` share the
native output directory. If you configure CMake with
`-DVERTEX_NATIVE_DIR=/absolute/path`, export the same `VERTEX_NATIVE_DIR`
when running Python to load the modules and AOT artifacts together.
Without an override, a checkout uses `build/native` and a wheel uses the
libraries installed under `enjade/solver`.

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

This checks package isolation, single and multiple worlds, and reset/replay. Run the unit suite from the checkout with `python -m pytest`. The suite rejects runtime CuTe compilation. Physical validation uses the [contact fixtures](../experiments/contact/README.md) separately.

## Kernel authors

Declare structural variants with the local variants decorator and expose aot_exports and aot_arguments. Keep scene dimensions, time step and material parameters as runtime inputs. Regenerate the bindings and manifest through CMake whenever the export inventory changes.
