# 接触实验交接 · 2026-11-27

## Franka 中央抓持通过十秒保持

314/kp4，布中央预置 22 mm 褶，指夹张开且接触力历史为空。从第零帧抬升到第 257 帧，随后保持 1200 帧，120 Hz。使用超弹性、原生最大坐标 ABD PCG、5 outer × 10 PCG。Hybrid 毫米方案在预测和前四次修正使用最大坐标标量 DAT 加点 DAT，最后一次修正使用毫米目标的空间 dual simplex。FB 零点取布 0.5 mm、刚体 0 mm。

漂移取相同九个布材料点中心在手掌局部坐标中的十秒净位移。两组均完成保持，两指持续承载。四次运行至第 257 帧的位置和刚体位姿逐帧一致。低频修正从第 258 帧开始。

| 保持设置 | 十秒漂移 | 保持段平均整帧耗时 |
|---|---:|---:|
| 关闭低频修正 | 10.75–11.16 mm | 5.65–5.70 ms |
| 64 模态，交换顺序复测 | 2.03 mm，两次一致至 0.01 mm | 5.79–5.82 ms |

低频修正使这组漂移减少约 81%。此前最大坐标、无低频对照为 8.18 和 8.63 mm。按本轮“无大幅退步”的标准，中央保持通过。历史亚毫米记录使用不同配置。[逐次测量](franka-center-hold-2026-11-27.json)

## 复核范围

以上测量仅适用于预置褶皱的中央保持。平布起褶和搬运需分别验证。新实验按[接触入口](../../experiments/contact/README.md)选择场景，使用[当前预编译产物](../build.md)，先验证夹层，再进行 Franka 验收。

[拖布异常的冻结输入分析](viewer-688-first-outer.md)记录了第 688 帧力的来源，尚不能据此确定此前积力的原因。

### 2026-12-06 · Cloth final LP
User requested scalar truncation by default for cloth at final Hybrid DAT acceptance, retaining component truncation as an option. The 10547 restart exposed direction changes when the final LP independently clipped XYZ.

Implemented in the CuTe AOT final LP with shared per-vertex columns. Built hybrid_dat_kernels and cute_kernels in build/cmake. Targeted pytest in tests/test_public_api.py and tests/test_solver_budgets.py passed 13 cases including oblique plane caps in unit and mm. Results in results/cloth-final-eH1k. Use freeze3, freezecomponent3 and freezemm3 only for the frame-55 check (restored reference position, candidate buffers and plane caps, 1059 rows). Earlier probes used stale reference data. Component output matched the saved original exactly. Scalar 1105 moved (0.06193, -0.14161, 0.02383) mm in both scales. scalar-ypxV matched the independent scalar HiGHS run at every saved position for 600 frames. component2-rFce is the explicit component replay. This is a configuration and numerical check, not a guarantee of recovery.

### 2026-12-06 · Recovery of 1105–1146
See results/edge1146-ObBD. Production 5×10 scalar final LP, 1145 pinned. base-dHTH and off-qOyy reproduced the 600 saved frames exactly. At step 601 final acceptance, rowbase-x67I row 22 (1145 vs 1106,1147,1146) forces 1146 alpha to zero. Its actual triangle gap is 0.50079472 mm, with barycentric weight 0.00000550 at 1146. The 0.8 µm guard consumes the remaining 0.795 µm clearance. post.py checks the swept candidates with all other accepted motions preserved. At 2% of 1146's chord all 8670 pass, at 2.1% that VT violates thickness. No change to production parameters.

### Frozen step 601, scalar SLP diagnostic
Offline pytest in results/slp601-pgHe passed on results/edge1146-ObBD/rowbase-x67I/snap.npz. Six monotone SLP updates from the saved GPU solution, with swept checks on 8,670 saved pairs. With the production 0.8 µm reserve, vertex 1146 stayed fixed. With only that reserve removed (0.9 approach factor retained), its fraction reached 0.013814581 and edge 1105–1146 shortened from 69.412303 to 68.962149 mm. This is a frozen-step result, not a trajectory or production change.
Explicit tangent-plane SLP (results/explicit601-8k2N) matched the distance derivative result for vertex 1146 after six updates. At the guarded start the weighted VT differential in mm is -0.02555202 du1106 - 0.00032985 du1146 >= 0. Both increments are nonnegative.

Step 601 read-only PCG replay results/pcg601-5cwq matched livebase-7A8h positions exactly. Use control[1] or current generation, not status[1], to enumerate live rows. VT 1145/1106,1147,1146 linearized opening 242.142 µm at final trial, with 1146 contributing -0.323 µm. EE 1145,1146/1106,1147 and VT give +105.848 and -1.074 N assembled vertical RHS at 1146 vs -105.762 N material. Large inherited multipliers already present before first PCG. No force intervention.

### Fixed grip lift after step 600
results/pinlift-MumN and results/pinramp-zQp8 replayed the first 600 frames exactly. Only target 1145 z changed, preserving history. Original height held 1146 fixed for 240 more frames. A 1.25 mm jump moved 1146 by 1.070 mm but raised summed local normal load to 7.615 MN before search overflow. A 120-frame ramp moved 1146 by 17.029 mm at step 605 and overflowed at 606. Neither demonstrated stable unloading. No capacity change.

Step 600 one-time local force reset in results/pinzero-QDAi. Exact 600-frame prefix, reset XYZ multipliers of three mesh rows and two floor rows only. All 240 subsequent steps completed. Edge 1105–1146 ended at 13.493 mm (jump), 10.976 mm (120-step ramp), 64.214 mm (no lift, local normal sum rebuilt to 221380 N). Prior unmodified lift controls overflowed. This does not establish full cloth recovery.

### Four-layer press, SI, isolated AOT
results/fold4-eP2X/test_press.py. Only orig-KVRm, disabled-hEFV and compliant-iqyd used intended 0.5 mm radius, 1.5 mm candidate margin, default 131072 search capacity. Earlier exploratory runs inherited 2/10 mm defaults and are invalid for this comparison. One flat-rest 924-vertex sheet initialized with three folds, 5 kg passive prismatic press, 120 Hz, 120 steps, Hybrid DAT 5×10. Disabled matches native positions exactly. Peak published DAT pairs 58498 vs 58503, mean nonzero mesh rows at frame end over last 30 steps 4321 vs 7976. Box bottom std 0.0362 vs 0.0084 mm. Experimental build overrides normal_response width to 0.5 mm throughout this SI scene. It uses incremental FB, not force replacement. No production changes.

### Four-layer press ramp
results/press20-OLQG. First 120 frames bitwise matched each respective 5 kg trajectory. Added vertical COM force from 0 to 147.15 N in 240 frames then held 120 frames, inertia unchanged. Original and compliant peak DAT counts 58681/58633, peak edge ratios 1.32172/1.02832. Last 120 frames center-height std 0.06417/0.03307 mm and stored ground reaction means 240.03/204.39 N. These are recovered forces, not proof of force balance.

Requested production defaults: 1 mm candidate range, 0.5 mm FB surface offset, 0.1 mm compliant layer. Add an opt-in warning for infeasible combinations of live linearized normal constraints, regardless of force history or topology.

Requested removal of the three SOC contact laws. Retain FB, min-map and both cloth final LP parameterizations. Friction timing is unchanged.

Requested optional outer-start Coulomb radius, with unchanged default. Compare the frame-101 cold folded drag and both 100 kPa sandwich masses at 5×10 against the pre-change AOT.

results/frozen-radius-tIzd, native AOT before change versus off: equal cloth positions at every step in all three runs. Frozen radius off/on peak stretch, final stretch, last 80 steps vertical cloth displacement RMS (mm/step): folded drag 5.838/3.166, 4.342/1.934, .13587/.07042, forward travel 39.97/63.41 mm. Sandwich 5 kg 1.246/1.008, 1.028/1.007, .00785/.02348. Sandwich 10 kg 1.016/1.019, 1.003/1.019, .00416/.00556. Drag includes commanded motion. Single paired runs, no claim of general stability. Focused pytest 20 passed plus 25 subtests.

### Final production choices and folded cloth example

The default friction cap now uses the incoming load for assembly and line
search, and the recovered load for projection. The earlier frozen-radius
comparison above froze both stages. Normal FB regularization remains fixed.
Contact feasibility checks are opt-in. Prediction initializes the trial
without advancing the anchor.

Run examples/folded_cloth_drag.py with --hz 30, 60 or 120. The 100 kPa sheet,
drive, friction, and 0.5 mm compliant width stay fixed. The only solver
intervention is Hybrid DAT versus global ACCD. The 30 Hz reference plate
travel was 42.22 versus 3.08 mm, and mean cloth travel was 3.96 versus
0.24 mm. At 120 Hz the plate traveled 51.35 versus 51.20 mm. These are
observations for this scene, not universal tolerances. Plate progress does
not establish that the cloth follows without slipping.

300 Hz diagnostic: isolate sensitivity to joint multiplier history and residual
forwarding at fixed 5x10 Native FB on the captured first-grasp trajectory.
Verify unchanged control against the recorded 135-frame prefix.

Main 454eeff, results/franka-main-300-QhJqST. 300 Hz original and RF-off
both reject frame 136 with no prior measured finger load. At joint carry
0.5 and 0 both complete 1050 frames, lifting cloth to 208 and 209 mm.

The follow-up sweep (results/joint-carry-tVujza) supersedes partial carry.
With full carry and fixed 1e6 penalty, 300 and 480 Hz failed at frames 110
and 86. Scaling by (reference_dt / dt)² completed 3.5 s at 120, 240, 300
and 480 Hz with peak cloth heights 209, 206, 216 and 210 mm respectively.
This first-grasp diagnostic does not establish full-fold acceptance.

TODO: Compare per-row joint penalties based on pre-joint diagonal compliance
against this time-step scaling across different link masses and inertias.
