# Contact Investigation & Production Defaults Handoff

## Production Defaults

- **Contact law**: Fischer–Burmeister (`fb`) by default, with `minmap` supported as an opt-in alternative. Legacy SOC contact laws have been removed.
- **Contact geometry**: `1.0 mm` candidate margin, `0.5 mm` FB surface offset (cloth `0.5 mm`, rigid `0.0 mm`), `0.1 mm` compliant normal layer. Contact feasibility warnings are opt-in.
- **Friction cap**: Incoming normal load is used for assembly and line search; recovered load is used for projection.
- **Dual-state & final LP**: Prediction initializes the trial without advancing the anchor. Cloth final Hybrid DAT acceptance uses scalar truncation by default (shared per-vertex LP columns), with component-wise truncation retained as an explicit option.
- **High-frequency joint penalties**: At 300–480 Hz, scaling joint penalties by `(reference_dt / dt)^2` with full multiplier carry avoids early rejection seen with fixed `1e6` penalties.

## Reusable Verification Baselines

1. **Pre-creased Franka center hold (10 s @ 120 Hz)**:
   - Model: 314/kp4 with 22 mm pre-formed center crease, native maximal-coordinate ABD PCG, 5 outer × 10 PCG, Hybrid mm DAT.
   - Reference 10 s drift (9-vertex center in palm frame): `10.75–11.16 mm` without low-frequency correction (`5.65–5.70 ms/frame`), reduced to `2.03 mm` (~81% reduction, `5.79–5.82 ms/frame`) with 64-mode low-frequency correction starting at frame 258.
   - Note: Pre-creased center hold does not substitute for flat-sheet crease formation or full-fold transport acceptance.
2. **8-layer folded cloth drag (`examples/folded_cloth_drag.py`)**:
   - Run with `--hz 30`, `60`, or `120` comparing Hybrid DAT vs. global ACCD at fixed 100 kPa sheet, friction, and `0.5 mm` compliant width.
   - Reference 30 Hz plate travel: `42.22 mm` (Hybrid DAT) vs. `3.08 mm` (global ACCD); at 120 Hz: `51.35 mm` vs. `51.20 mm`.
3. **Acceptance order**:
   - Select entry points from the [Contact Benchmark Allowlist](../../experiments/contact/README.md).
   - Use current AOT artifacts in `build/native/artifacts` and `build/native/pcg_artifacts` (see [Developer Builds](../build.md)).
   - Always pass sandwich cases before running Franka acceptance.
   - Use `control[1]` or the current generation (not `status[1]`) when enumerating live PCG rows in read-only diagnostics.

## Open Engineering TODO

- Compare per-row joint penalties derived from pre-joint diagonal compliance against `(reference_dt / dt)^2` scaling across varying link masses and inertias.
