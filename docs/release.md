# EnJade release status

The checkout builds EnJade 0.1.0. For platform and toolchain requirements, see
[installation](sphinx/install.rst) and [developer builds](build.md). Follow the
[release checklist](release-checklist.md) when validating a distribution.

The simulator uses precompiled GPU kernels. Build for the target CUDA
architecture. Installing a wheel does not compile the kernels on the target
machine, and the wheel filename does not encode the GPU architecture.

Runtime tests, physical validation, and throughput measurements are separate
checks. See [known issues](sphinx/known_issues.rst) for active runtime
limitations and [throughput](records/throughput.md) for current benchmark
methodology.
