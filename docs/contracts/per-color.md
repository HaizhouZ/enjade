# Per-color fusion experiment

Authorized 2026-09-24: independent `Documents/vertex_lab` Git repository; TileLang fused solve/DAT core, existing external collision detection, focus on single-step latency and data reuse.

1. Import real soft-gripper/cloth inputs without modifying Newton or Moto. Record source hashes, units, materials, timestep and color order.
2. Preserve original local material, bending, inertia, contact/friction, prescribed vertices, per-color DAT and dual laws. No extra damping, displacement caps, material changes or omitted force terms.
3. Implement split and fused versions from shared numerical expressions. Fusion moves the color loop into GPU execution; every required cross-block dependency uses a supported cooperative barrier. Never substitute block synchronization for grid synchronization.
4. Keep full DAT candidates including unforced contacts and update every vertex affected by truncation. Collision candidates may be frozen only inside their original refresh interval; frozen-state kernel probes must not be presented as complete physical steps.
5. Validate numerical components against the existing native oracle, then every color and complete sweeps on the same inputs. Inspect generated code, active launch dimensions, and cooperative residency. Compiler success is not correctness.
6. Measure warm single-call GPU and host-completion latency separately (p50/p95/p99), including realistic payload. Report compilation/setup separately. Do not turn batch throughput into latency or kernel latency into full simulation latency.
7. Full dynamic claims require external collision refresh and evolving contact history. First-stage kernel validation alone does not prove grasp success or high-frequency physical accuracy.
8. Keep failed tests and unresolved discrepancies visible. Commit reviewed source/docs and compact results locally; ignore environments, large captures and generated binaries. No remote publication requested.

Prior evidence: `/home/harper/Documents/moto_sim/docs/records/newton-dat-sweep-study.md`. These records do not authorize adopting experimental changes in either existing repository.
