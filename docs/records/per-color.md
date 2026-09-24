# TileLang per-color experiment

2026-09-24. User requests direct TileLang implementation of the fused solve/DAT inner loop in a separate `Documents/vertex_lab` folder, with Git. Preserve per-color DAT; focus on reducing per-color communication and high-frequency single-step latency.

- [x] Create independent Git repository and isolated environment directory.
- [ ] Verify TileLang cooperative synchronization on the current GPU/backend.
- [ ] Implement original local solve, contact and DAT; shared split/fused computations.
- [ ] Validate components and real-state color/sweep outputs against the native oracle.
- [ ] Measure realistic split/fused single-call latency and document limitations.
- [ ] Commit reproducible source, concise evidence and commands; verify clean Git state.

Authority: [contract](../contracts/per-color.md), [math](../math/per-color.md), [terms](../contracts/vocabulary.md). Newton/Moto source repositories are read-only inputs for this experiment. Earlier Warp latency is not a bound on this implementation.

Environment setup: initial dependency resolution attempted to download another Torch despite the reusable host installation; stopped before proceeding, then install TileLang with explicitly selected dependencies. No shared environment modifications.
