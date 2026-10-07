# Franka sand bag — 2026-10-07
User request: another Franka demo carrying a plastic bag of sand from the ground onto a shelf.
- [x] Implement explicit granular material, preserving existing liquid/elastic behavior.
- [x] Run lift/transfer/release with FEM bag and native MPM contacts.
- [x] Render and publish video promptly.
Inspected: mpm-lite, mpm-fem-contact, mpm-liquid-bag contracts and mathematical references; Franka pour example and rendering pipeline.
Use established kinematic neck attachment (not dynamic grasp acquisition), with release on the shelf. No additional dynamic robot debugging.

Material verification: PYTHONPATH=src .venv/bin/python tests/mpm/check_sand.py passed: no-yield state preservation, rotation objectivity, nonincreasing elastic energy and total-volume identity. Maximum cone residual 0.01465 Pa (FP32). This is the explicit neo-Hookean relaxation variant documented in docs/math/mpm-sand.md, not the paper's Hencky return map.

Full run: 360 frames, 6 s physical time, 25.548 s simulation loop after first compilation. 264 particles / 0.825 kg sand, 217 shell vertices, 20x5, dt=1/240. No solver error, no escaped particles at any saved frame. Final bag bottom z=0.245478 m versus shelf top 0.245 m. Neck released at t=4.5 s. Mean total granular volume ratio 1.20281 (tensile plastic dilation, not an incompressible-sand claim); max sand speed 0.08196 m/s at t=6 s.

Delivered: results/mpm-lite/franka-sand-bag/video.mp4, H.264 1280x852, 121 frames at 20 fps, 6.05 s. Inspected lift and final released-bag renders. Final bag bounds [0.51175,0.24712,0.24548]–[0.65961,0.38126,0.35597] m lie over shelf footprint [0.40,0.15]–[0.68,0.45] m. Neck mean height falls from 0.447 m to 0.25580 m after release, confirming support is no longer prescribed. Material CUDA-graph replay matches direct relaxation; liquid regression passes. Page: http://127.0.0.1:8787/franka-sand-bag/index.html . No dynamic grasp-acquisition, calibrated sand, or convergence claim.

## User correction: dynamic grasp, 2026-10-07
User rejects prescribed attachment and requests dynamic grasp. Reopen grasp acceptance; previous completion applies only to the labelled kinematic video. Remove all bag pins/target writes and moving-body pose targets; retain physical robot joints driven through joint controls, native finger contacts and friction.
- [x] Verify dynamic grasp/lift/place/release without bag attachment.
Visual diagnosis: rest cavity 1570.70 ml versus initial sand 515.63 ml; at frame 75 cavity remains 1585.02 ml. No air pressure model exists. The prescribed rest shell is pre-bulged and the neck was a fixed circular ring. Sand uses only 2.6 grid cells across bag diameter (h=50 mm); render reconstructs with 7.25 mm Gaussian smoothing plus 8 Taubin iterations. Film shader has metallic=0.5 and grain noise uses unscaled generated coordinates: these also weaken plastic/grain appearance. These findings are not a calibrated-material acceptance.

First dynamic run is a failed grasp despite valid integration: neck falls below fingertip before closure (at t=.05 s neck z=.24245, pad lower z=.24599). All sand remains on floor. Lower grasp pad by21 mm to overlap the neck and close within0.18 s; apply12 N commanded closing force per finger (mu=1, required static normal about4.05 N per finger for0.825 kg load). These are joint inputs, not position constraints. Add explicit lifted/placed/contained task gates.

Dynamic acceptance: results/mpm-lite/franka-sand-bag-dynamic-grip/report.json task_success=true, 360 frames / 6 s, 30.543 s simulation loop, max accepted joint residual9.76894e-6 m, no escaped particles at any saved frame. Sand COM reachesz=.380688 m, finalbag bounds [.453260,.238064,.245474]–[.589306,.377700,.363783] m entirely over shelf footprint; final max particle speed .013308 m/s. Only joint controls written while stepping; zero shell pins and all9 moving robot bodies dynamic (constructor assertions). No attachment fallback. Renderer removes film metallic term and makes sand grain shading resolvable; pre-bulged shell rest geometry and coarse5cm MPM grid remain limitations, not fixed by shading.

Dynamic video published at existing /franka-sand-bag/index.html; historical prescribed-attachment video retained under /franka-sand-bag-kinematic/. Checked lift and final frames and encoded H.264 artifact.

## Sand spreading request
User: wants to see sand spread. Extend the dynamic demonstration with an open bag-mouth tilt, then falling/spreading sand; no particle edits. Preserve the accepted carry scenario.
- Cancelled by explicit user clarification: no spilling or spreading.

## Corrected intent: densely filled sandbag
User explicitly rejects spilling: wants a compact, visibly granular sandbag without a large air cavity. Cancel spill branch (IK preflight failed before any simulation); remove its code. Preserve dynamic friction grasp. Reduce rest cavity from1570.7 ml to624.56 ml around515.625 ml initial sand, retaining sand mass0.825 kg. Particle containment checked before simulation (264/264). Improve grain surface readability and offer a close camera view.
- [x] Verify packed bag dynamic carry and publish granular close-up; physical surface containment remains open below.

Packed bag first run remained contained but lost grasp with an8 mm-wide neck; task_success=false. Retain the previously verified24 mm mouth and28 mm gripping collar while keeping only the lower bag body compact. No particle/solver/drive changes. Cavity/fill metadata now computed from actual mesh, not manually stated constants.

The packed collar run also missed rather than slipped: at t=.1 s neck drops toz=.20418 m, already below pad lowerz=.22439 m. Correct pregrasp aperture to31 mm (28 mm collar diameter plus3 mm clearance) and close over60 ms fromt=0, with12 N ramp over40 ms. Only joint initial configuration/control timing changes; no attachment.

Packed-close acceptance: 360 frames, task_success=true, 31.84287 s simulation loop, same0.825 kg sand. Rest cavity654.540 ml (was1570.70 ml), initial material volume515.625 ml. No particle centers outside at saved frames, max accepted joint residual1.63068e-5 m, final bag bottom.24544834 m versus shelf.245 m, final max particle speed.00698588 m/s. Dynamic friction grasp with zero shell pins is preserved.

Rendering: 20,000 procedural surface grains, radii.45–.80 mm, sampled from reconstructed MPM surface. These are rendering geometry, not DEM particles or physical grain trajectories. Published close-up is frame180; video121 frames at20 fps.

OPEN: closed-rim geometric cavity/material-J volume comparison gives654.540/515.625 ml atframe0,638.785/532.658 at180,397.004/565.109 at360. Particle-center containment does not establish continuum surface containment. Coarse5cm grid,264 particles and volume-preserving smooth reconstruction remain limitations; apparent surface protrusions must not be called physically verified sandbag contact. No clipping or particle edits applied to conceal this.

## Persistent inflated look and exposed sand — 2026-10-07
User asks why the packed video still looks inflated and why sand appears to overflow. Diagnosis only; no production change.
- [x] Audit saved particle centers versus rendered surface containment.
- [x] Identify geometric and rendering contributions to inflated appearance.
- [ ] Resolve physical support versus reconstructed surface discrepancy; previous open ticket remains open.
Evidence: results/mpm-lite/franka-sand-bag-packed-close/surface-containment-audit.json. Area-weighted sampling of2000 reconstructed surface points per frame, seed123, against bag closed with diagnostic rim cap: outside fractions frame0=35.0%,180=69.4%,360=83.45%;95th-percentile outside distance3.507/6.723/10.563 mm. All264 particle centers are inside at each audited frame. These are sampled reconstruction measurements, not escaping physical particle fractions. Grain geometry adds up to roughly1mm more exterior extent.
Renderer reuses liquid Gaussian reconstruction (sigma7.25mm,8Taubin iterations, target total material volume) without bag-boundary constraints. Sand surface is therefore not the contact surface; adding grains cannot correct this mismatch. Bag starts as a revolved rounded cavity,654.54ml versus515.625ml material volume, and retains an89mm hollow neck abovez=.158m. Film Fresnel rim highlights amplify the smooth hollow-shell silhouette. No gas pressure model is present. Final geometric cavity397ml versus reconstructed564ml proves incompatible represented volumes subject to closed-rim/self-intersection caveats; it does not by itself identify which MPM/contact/history component is erroneous.

## Sealed construction sack on ground — 2026-10-07
User requests (1) a sealed construction-style sandbag on the floor, (2) corrected rendering. Remove robot/carry from this new demo; retain old results. Use a closed, flat pillow shell with sealed perimeter, dynamic FEM and MPM under gravity, no pins. Render its opaque woven sack exterior directly from accepted FEM positions; do not generate or display an unconstrained liquid-style sand isosurface. This is an exterior view, not a proof that continuum contact has been fixed. Keep internal particle-containment and material/cavity-volume diagnostics visible.
- [x] Run sealed dynamic bag on floor; check closure, finite states, containment and floor support.
- [x] Render accepted surface, sealed stitching, cloth weave and floor shadow; publish video and still with the user-requested two-arm extension.

Sealed scene geometry validation: first builder rejected coincident corner faces before simulation. Corrected corner triangulation so both panels meet only along shared perimeter edges. Validated770 vertices,1536 triangles,80 seam vertices; watertight and consistent outward winding, positive volume3.73675 L, minimum triangle area1.03131e-4 m². Initial material volume94% of cavity,5.620kg at1600kg/m³. Initial exterior preview inspected; no open neck or independent sand surface. Dynamics capture is still pending; preview is not accepted as the final settled result.

Sealed ground run completed120 frames/2s: native20x5,1568MPM samples,770FEM vertices,5.62007kg,15.614s simulation loop after first compilation. No escaped particle centers; final sack thickness62.666mm, bottom0.3356mm abovefloor, max particle speed3.370mm/s. Actual accepted exterior rendered and inspected. Material volume3.50989L versus cavity2.86393L remains an open continuum-contact discrepancy, not hidden by exterior rendering. User subsequently requests two Frankas to insert fingers underneath both sides, lift and move onto a shelf; this extends the active task.
- [x] Plan and check both insertion/lift/transfer/withdraw trajectories.
- [x] Verify dynamic two-arm lift and placement; no pins or attachment.
- [x] Publish updated two-arm video using sealed FEM exterior.

Two-arm plan:450 frames/7.5s, two opposing Frankas, finger aperture70mm. Insert from0.25–1.10s with20° downward pitch, lift350mm from1.25–2.70s, translate280mm toward shelf2.8–4.2s, lower148mm4.4–5.55s, withdraw5.8–6.8s. Full IK max residual3.78247e-9; tool geometry at initial/insertion keyframes clears floor by2.103mm. Native joint targets only. Robot preview binding verified for116 Menagerie pieces across20 bodies. Separate scenario uses25³ grid with40mm spacing so the full transfer remains inside the domain. Particle mass, shell and20x5 budget retained.

First two-arm test completed450 frames but failed lift and placement: open fingers alone did not retain the bag as they rose. No particle centers escaped, joint constraints stayed accurate; sack remained on ground. Preserve results/mpm-lite/two-franka-sealed-sack as failure. Adjust physical grasp geometry: rotate jaws vertically, insert the lower jaw beneath each edge and close upper jaw onto the edge before lift;35N commanded closing effort per finger, released on shelf. This is a native joint drive, not a bag attachment. Mid-jaw height raised34mm to retain floor clearance.

Vertical jaw preflight rejected20° pitch because the broad hand body would hit the floor.45° pitch and mid-jaw height118mm clear floor by3.920mm at insertion keyframes. Second dynamic grasp run (two-franka-sealed-clamp45) passes450 frames/7.5s: lifted=true, placed=true,56.284s simulation loop; peak sack bottom327.854mm (256.854mm abovefloor); final bottom270.406mm versus270mm shelf. Maximum joint anchor residual10.133µm; no escaped particle centers at saved frames. Final bag bounds[.108557,.468347,.270406]–[.474380,.694780,.334577] lie entirely over shelf[.06,.43]–[.54,.73]. Final finger-vertex clearances84.85–127.62mm confirm withdrawn fingers are away from the sack (sampled vertex-distance diagnostic, not a triangle distance certificate). Final max particle speed8.159mm/s.

Continuum-contact issue remains open: final material volume3.84133L versus2.79967L geometric bag cavity, ratio1.37207. This task completes dynamic carry and the corrected opaque exterior presentation; it does not repair MPM continuum boundary consistency. No liquid isosurface, particle relocation or bag attachment used.

Published results/mpm-lite/two-franka-sealed-clamp45/video.mp4 (1440x960,H.264,151frames/20fps,7.55s). Inspected lift and release renders. Both /two-franka-sand-bag/ and the existing /franka-sand-bag/ now point to this result. Numerical continuum-volume ticket remains open and disclosed on page. No commit requested.

## Review fixes and return to SPD — 2026-10-07
User authorizes fixing both review findings before returning to the membrane SPD discussion.
- [x] Preserve collision membership and DAT ownership under color_spatial vertex reordering.
- [x] Support short two-arm plan-only runs without dropping the insertion-clearance preflight.
- [x] Re-establish the existing SPD evidence and remaining question from robot-articulation.md; no unrequested production tangent change.

Review-fix verification: tests/body/check_model.py passes nonidentity mask/group reordering and source immutability; plan(0/30/75) retains all clearance checks and exactly matches the saved full-plan prefix. Negative lengths rejected. Ruff and diff whitespace checks pass.
