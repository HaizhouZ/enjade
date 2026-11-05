# Contact investigation handoff

Updated 2026-11-05. This file contains the verified current status and evidence
locations. It is not a production algorithm specification or permission to run
historical scripts.

## User objective and constraints

Preserve the observed low sandwich motion with complete contacts and make Franka
complete both folds. The cause of the transfer failure remains unresolved.
Do not replace the objective with a smaller residual or a quiet but locked cloth.

- Cloth position initial is the inertial target, verified per frame. Do not use
  current-position initialization as a solution or silently change body initial.
- Keep full VT/EE coverage and the existing scene/iteration budget. Point-only
  sampling is not an acceptable solution.
- Use current `build/native/artifacts` and `build/native/pcg_artifacts` only.
- Use [the executable allowlist](../../tests/contact/README.md). Source snapshots
  and old result-folder launchers are evidence, not alternate test entry points.
- Each intervention requires a native/disabled control and actual source, model,
  initial state, settings and loaded-AOT provenance in a fresh output directory.
- Sandwich acceptance precedes Franka acceptance unless the user explicitly
  requests a different diagnostic. No full regression for small experiments.
- Production arithmetic is FP32. Offline FP64 reference analysis is permitted.
- No production adoption of experimental contact updates has been authorized.
- Do not spawn agents unless the user requests it.

## Verified observations

All paths below are relative to `results/contact-checks/`. The height metric is
maximum per-vertex height range relative to cloth mean over the final50frames;
it includes drift and is not a pure oscillation amplitude.

| Evidence | Actual observation | Limit |
| --- | --- | --- |
| `fba-warmstart-20261105-001` | Actual upstream FBA with target initial: OFF0.076123mm, ON0.079636mm. Each repeats bitwise; OFF reproduces the prior upstream trajectory. | The user sees no meaningful visual difference. Official warmstart excludes face/self rows; this is not an all-feature warmstart test. |
| `al-fb-full-state-target-20261104-001` | Vertex native lifecycle with full FB/radial response, within-frame internal carry and zero force births:0.00008723/0.00016900mm. | Composite experimental update, not original AL or an isolated causal explanation. |
| `native-minmap-target-20261104-001` | With the same radial/state policy, minmap normal gives0.141038/0.151547mm. | Low-motion observation remains valid; finite-budget FB/minmap equality is not established. |
| `native-fb-stiffness-target-20261104-002` | Composite AL/FB-derived-stiffness update gives0.0305/0.0724mm. | Its tangent cap was formed before replacing normal force. It is not a stiffness-only intervention. |
| `full-factorial-target-20261104-002` | 160×2 trajectories were computed; low-motion outputs remain evidence. | Factor isolation was invalid. Do not reuse the reported necessary/sufficient conditions or causal ranking. Generator and dispatcher deleted. |
| `franka-factor-target-20261104-006/native` | Accepted native Franka completes both folds; drifts12.390/5.861mm. Disabled matches bitwise. | Earlier003 used wrong6D/DAT2/LSoff/adaptive controls and is excluded. |
| `coherent-contact-redo-20261105-001` | Native/disabled match bitwise. Updated zero-force candidate passes first fold19.711mm but fails second350.029mm. History candidate fails first119.329mm and second479.944mm. | This recipe fails grasp acceptance. It does not invalidate the separate positive sandwich observations. |
| `coherent-contact-redo-20261105-001/sandwich` | Native2.482mm; zero repetitions15.85/.512mm; history.883/9.10mm. | Large repeat variability. These ranges alone do not establish renewed high-frequency vibration. |

## Current production and experiment boundary

Native AL has one fixed force recovery path under
[the production contract](../contracts/dual-state-local-pcg.md). Do not introduce
an experimental selector for it. The2026-11-05 cleanup removed discarded force
calculations from history publication; it is not a vibration repair.

The current `run_franka_factor.py` adapter is the explicit recipe in
[its contract](../contracts/contact-franka-factorial-experiment.md). It uses the
same normal force for assembly, Coulomb cap and contact work. Its completed
Franka cases failed. `franka-wiring-audit-20261105-001` pins the earlier adapter
and native audit; that old adapter is no longer a runnable option.

The preserved AL/FB and no-bulk source fixtures are byte-identical historical
inputs, with SHA256 manifests. They preserve the positive reproduction code;
they do not certify its causal interpretation. The current transfer runner
records current source/AOT directly and requires matching native controls,
without reading code or fingerprints from an old result directory.

## Fixed Franka input

Use `build/production-acceptance/franka-combined`:

| File | SHA256 |
| --- | --- |
| model.npz | 3cfc487b729fdd7edaf0440d777bc07f9282415aa4e06f6b0f0b8eb54901c18f |
| motion.npz | 91beeae0e54ef8b011a50a71e23b1aae4c6ec1eed6302fd6322b390b47b34b66 |
| run.json | e1a46d37f0ebdd324a02310800f43c974e45d5763ad651ad62a07c4aec58eff8 |

41×41cloth,1260frames,dt1/120,5outer×PCG10,RF,ABD12,jointDAT8,line search ON,
recorded GPU joint targets and live gravity compensation. Transport windows
180–420 and840–1080. Existing per-fold drift limit26.16295mm.
Upstream FBA checkout revision: `0d6bb6faa7c4a8820176bccad7c26b665ca6b553`.

## Cleanup and verification

User requested actual removal of obsolete code and incorrect documents, followed
by commit. Production source and AOT are unchanged during this cleanup.

- [x] Remove invalid factorial generator/dispatcher/selector and retired runners.
- [x] Remove obsolete audit option and old result-directory dependency from transfer runner.
- [x] Preserve raw trajectories, videos, source snapshots and positive reproduction bytes.
- [x] Delete incorrect/retired design documents and the contradictory accumulated narrative.
- [x] Replace the handoff and allowlist with one current account.
- [x] Verify local imports, CLI removal/control refusal and source-fixture identity.
- [x] Commit cleanup.

Previous production-cleanup checks: eight mesh and eight plane history cases
pass; zero-force payload isolation/reactivation passes;48relevant AOT variants
verified after rebuilding one stale plane variant. Full regression was not run.
These checks do not establish sandwich or Franka acceptance for an experiment.

Open work: explain and fix the transfer failure without losing complete contact
coverage, target initialization or the fixed budget. No unique cause has yet
been isolated; no production contact-law fix is claimed.

Cleanup validation: local syntax/import checks pass; three CLI checks reject the
removed options or missing matched controls before creating outputs. The retained
FB-positive generator passes its original byte-hash guards before simulation.
All five versioned source-fixture hashes match; numerical adapters and original
AL/FB fixture are byte-identical to the preceding commit. No simulation rerun.
