# Local implementation results — 2026-09-25

User authorized the local resource-audit changes. Implemented exact incidence/element access copies and a dense contact/solve stage experiment in TileLang. Original split remains default: **none establishes a useful complete-step improvement**.

Paired full50-sweep substeps, h=1/480, native110 warmed input, original materials/contact/DAT, viewer paused. CPU numerical validation was not used. Each row has its own interleaved baseline; do not compare different rows' baselines as variant effects.

|Change|1world baseline→candidate ms|8world baseline→candidate ms|
|---|---:|---:|
|Full incidence copy|11.089→10.998|36.004→45.924|
|Incidence corners, per-element floats|12.614→12.930|36.540→38.680|
|All records per element|10.721→10.968|36.007→35.940|
|Separate dense contact/solve, compact scratch|10.286→16.143|35.050→41.171|

The initial vertex-indexed AoS scratch was also slower (10.616→15.756ms;34.656→41.471ms), then replaced by compact component-major color-local scratch. Records are prepared on GPU once per substep after original prior preparation; topology replacement recreates plans, material/rest edits are seen at the next preparation. Nothing caches current nonlinear geometry.

NCU observations on8world/color0, separate isolated captures:

- Full expansion reduced theoretical global sectors1.936M→1.520M while measured DRAM reads rose11.52→15.24MB in its paired capture. Shortening indirection did not compensate for the duplicated footprint.
- Per-element storage reduced sectors to1.516M but retained92registers/thread and showed no stable complete-step improvement. Sector reduction alone was an insufficient optimization target.
- Staged material uses94registers/thread, so removing contact/solve did **not** reduce its register ceiling. Dense finish has56blocks,84registers/thread,15.53% achieved occupancy,0.06 eligible warps/scheduler and5.71% issue-active cycles. Its isolated duration is40.960µs; material73.984µs versus combined baseline87.168µs. These replay times are diagnostics, not an additive complete-step prediction.
- Compact incidence preparation is126.368µs in the isolated8world capture. All full-step figures already include preparation.

Correctness evidence is in [local-changes-results.json](local-changes-results.json): native56/110/156, mixed8world color comparisons, dense duplicated contacts, material/rest edits, topology replacement/reset, empty materials. Small staged rounding differences follow the existing serial-contact grouping; no successful evolving grasp is claimed. Performance/physics tickets remain open.

Reproduce with `scripts/check_inplace_gpu.py --pipeline ...`, `tests/check_pipeline_lifecycle.py`, `tests/check_local_empty.py`, `scripts/benchmark_inplace.py --variants native ...`, and `scripts/profile_local_changes.sh`; summarize saved evidence using `scripts/summarize_local_changes.py`. Raw captures/samples stay under ignored `results/`.

Thread-selection correction: installed TileLang `language/kernel.py:113–114` substitutes128 when `threads=None`. Our layout was inferred, but launch thread count was a fixed library default, not a workload-optimized compiler choice. Earlier descriptions of “compiler-selected thread count” overstate what occurred. New code sets no manual thread/warp layouts. User subsequently asks whether CuTe DSL is preferable; no backend migration or deletion is authorized by that question alone.
