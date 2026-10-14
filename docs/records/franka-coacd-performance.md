# Franka CoACD performance experiment

2026-10-14 结果目录清理：按用户要求仅保留综合网页引用的视频、双 Franka 封口沙袋与 Franka 倒水两个 MPM 视频，以及 Franka 成功结果/旧基准数据。下文历史 results 路径是当时证据的位置，许多中间实验现已删除，不再表示文件仍可用。当前保留清单与文件哈希在 `results/cleanup-manifest.json`；清理不关闭未解决问题。

2026-10-12 诊断更新：用户已明确C/D外端位置，文末“C/D factor revalidation completed”记录19组新运行及已有轨迹复测。持续交错求和、DAT、RF、阻尼和历史干预均可在C区改变拱起；此前未定位部位时的排除结论不得继续使用。生产代码本轮未改。

2026-10-12 comprehensive conclusion audit (user: “重新核对所有结论”). Scope: all conclusions used to explain or declare resolution of the Franka cloth visual/contact regression, including baseline/material comparability, production vs private variants, normal/tangent terminology, RF/FP64, DAT, friction, damping, grasp gates, remote/contacting primitives and performance-to-video extrapolation. Historical measurements outside this symptom are checked for scope rather than silently converted into a new benchmark request.
- [x] Recompute old/current/faulty/perturbed trajectory comparisons and verify source/input provenance; execute the unmodified production fold entry point again.
- [x] Audit every visual-cause/remedy assertion against the user's rear-of-one-finger location and the actual measured variable.
- [x] Recheck material/friction identities, precision/iteration scope, transport gates, and claimed invariant tests from primary saved arrays/scripts.
- [x] Replace conflicting current-status prose with a scoped claim ledger; distinguish confirmed facts, withdrawn attribution and unresolved issues. Preserve raw evidence.

本次复核结论（以此表限定下方历史记录的解释；历史实验数值不等于当前问题的归因）：

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| AUDIT-01 | P1 | **目标部位错误**：82号点及其局部模态主要针对两指之间，不能代表用户指定的单指后侧 | 用户明确纠正；`clamp-damping-20261012/video-review/closeup-0144.png`显示测点位置 | 撤回所有从该点外推到用户症状的归因；位置现已确认为C/D，详见文末C/D复测；此前错误归因保持撤回 | done | 重新核对所有结论 |
| AUDIT-02 | P1 | **当前生产与实验分支混淆**：旧算术、一次seed扰动和FP64旧算术均不是当前未修改生产运行 | 审计目录`audit.py/audit.json`、各replay脚本、修正后的diagnostic_arithmetic元数据 | 生产验收使用本次fresh-production；实验只能报告各自适用范围 | done | |
| AUDIT-03 | P2 | 旧20×5基准可复现，这一事实保留 | recovered_old vs old：1261组q/pose、1260组control全部逐位相同 | 保留作为明确基准，不替换为45×45普通cloth或不同法向版本 | done | |
| AUDIT-04 | P1 | 当前原生路径的第一次夹紧**没有重现相对旧基准的几何差异**；不能把实验中的差异称为该生产用例的复现 | 重新执行未修改examples/franka_fold.py共1260帧；整块1681点cloth与old在frames0–243逐位相同；fresh与saved production全程q/pose/control相同 | 该结论覆盖整块布，不依赖82号点；不否定其他视频/版本/阶段的用户观察 | done | |
| AUDIT-05 | P1 | 当前生产与旧视频**全程一致**的说法不成立 | 首次q/pose差异frame244；全程cloth最大坐标差62.059mm；第二折参考从601起因输入变形不同而改变 | 限定为前243帧一致；后续形状/震动未获完整视觉验收 | open | |
| AUDIT-06 | P1 | “这是现实中的屈曲/已解释用户问题”撤回 | 负曲率、局部放大和独立能量梯度在选定局部样本成立，但部位不符且无真实材料标定 | 仅保留模型内局部模态证据，不作为现实合理性或后侧异常解释 | done | |
| AUDIT-07 | P1 | “浮点误差就是根因”及“旧求和顺序普遍更稳”均无证据 | 95组实测seed，旧顺序更近FP64为27、新为30；一次扰动使82号点轨迹变化，不能证明RF递推错误或用户部位根因 | 保留数值敏感性事实，撤回普遍稳定性/因果外推 | done | |
| AUDIT-08 | P1 | “FP64已经排除了当前问题的精度因素”不成立 | FP64是旧RF/cache/无条件DAT余量分支，180帧，观测82号点；并改变了宽整数/BVH执行细节 | 保留该实验测量；不能据此排除当前单指后侧的精度因素 | done | |
| AUDIT-09 | P1 | “法向导致震动”未建立；材料法向刚度与接触几何法线必须区分 | f2d3798在2026-10-05 16:56+08修改的是材料法向刚度近似；没有针对用户部位的单变量因果证据 | 保留用户已授权的生产近似；不把接触法线宣布有错或已排除 | open | |
| AUDIT-10 | P2 | 旧/当前材料、质量、刚体、关节参数相同，这一事实保留；**物理合理性未验证** | old/fresh所有model.data、rest、bodies、joints逐项相同；摩擦1.6/0.7，阻尼时间6.67e-7s/5e-6s；单位/来源复核通过 | 相同参数只排除这两个版本之间的参数变更，不能替代材料标定 | done | |
| AUDIT-11 | P1 | “不是阻尼问题/加阻尼无效于用户症状”撤回 | 五组480帧实验有效但主要观察82号点；零阻尼甚至只是改变升起位置；未定位后侧 | 保留原始轨迹供正确部位复查，不排除阻尼或材料模型 | open | |
| AUDIT-12 | P1 | 去掉指头摩擦不能验证可用修复；摩擦/接触历史根因仍未确立 | 去摩擦会改变夹持和载荷；采样投影/AL公式误差小，有限迭代仍有正相对功；追加outer未全收敛 | 不改生产摩擦；局部算式一致不能证明全局历史/耗散正确 | open | |
| AUDIT-13 | P1 | “5次PCG不是问题”“DAT无关”等全局排除不成立 | 冻结系统增加inner、选中点DAT=1只约束局部样本；没有验证目标部位的完整非线性接触收敛 | 删除对预算/DAT的全局因果排除；既有几何/算子测试仍保留其范围 | done | |
| AUDIT-14 | P1 | “不脱手即视觉正确”不成立，且曾把中心漂移误称单点最大漂移 | 当前第二折中心漂移7.139mm，独立重算单点最大24.775mm；原验收阈值26.163mm只作用于中心 | 更正字段描述；不新增或修改验收阈值冒充用户视觉验收 | done | |
| AUDIT-15 | P1 | 已复现混合胶囊用例第二抓失败：旧工具偏移使布落在指垫下方 | capsule-contact-fix-20261012：几何定位修后第二折漂移2.998mm，三组1260帧通过；远置/普通cloth、pose、control逐位相同；混合双指保持载荷至计划松手 | 已修复示例抓取几何；不外推任意primitive场景 | done | y：解决它 |
| AUDIT-16 | P2 | 性能数字不能证明折布视频或后侧物理正确 | final-burst/recovery.json为45×45 frame144单帧回放；BSR W1中位5.229ms；视频是41×41耦合PCG全程，非全程burst | 保留历史定范围测量，不宣称连续burst折布已验证；本次未重测性能 | done | |
| AUDIT-17 | P1 | 视频截断及实验元数据不实已纠正 | 原比较被min帧数截到144、1.233秒；六组run.json复制1260帧/原阻尼，实际480帧/变阻尼 | 原件保存在run-before-audit.json，修正有效frames/duration/material及算术分支；轨迹不改 | done | |
| AUDIT-18 | P1 | “全部问题已经解决”撤回 | 用户后侧症状未完成对应诊断；后续视觉未验收；接触胶囊第二抓取仍失败 | VISUAL-03保持open，不能把上述审计完成等同修复完成 | open | |
| AUDIT-19 | P1 | DAT逐点缩放确实会在接触附近额外引入瞬时面内压缩；其对C区后续拱起的间接因果尚未确认 | `results/franka-dat-compression-20261012/report.md`：seed-order142预测阶段triangle320压缩2.092%→5.545%，165少走0.506mm；outer0已恢复至2.101%。目标triangle480在80–180每次DAT比例均1，其frame160的4.543%压缩在trial已存在；两组轨迹逐位复现 | 继续区分瞬时差异接受改变接触集合/历史的影响，与求解器和刚体运动自身的分歧；不直接加应变限制或关闭DAT | open | |
| AUDIT-20 | P1 | C侧247在受压状态出现局部负刚度，160帧20×5结束仍有显著非线性残差；当前轨迹不能当作已收敛的物理解 | `results/franka-force-rise-cause-20261012/report.md`：159局部含阻尼/惯性Hzz=−3.468193N/m，160最终Z残差+17.439961mN；独立RHS与生产误差≤2.75048e−7N | 后续需在正确C区验证非线性收敛与载荷/材料物理有效性；不能凭改求和顺序消失即认定修复 | open | |

审计证据目录：`results/franka-conclusion-audit-20261012/`。`audit.py`直接重算原始数组、参数和中心/单点漂移；重新运行divergence、amplification、damping检查只验证原始局部实验的自洽性，不恢复已撤回的外推结论。生产142个源文件和已安装artifact manifest与之前哈希一致。本次仅修改审计记录、实验元数据/渲染脚本，不更改生产算法或物理参数。

真实生产视频重制：`full-production.mp4`是old / fresh-production完整0–1260帧，316视频帧、30fps、10.533秒。`first-clamp.mp4`为0–240帧四角度对照、半速、121视频帧；全部几何正常显示，无82号点标注，无隐藏模型、无高度夸张。检查frame144四视图两列几何一致。它们替代实验视频用于“当前原生路径是否重现旧基准”的判断，但不把当前后续两折视觉标为通过。

2026-10-12 user correction: **the complained-of bulge is behind one individual finger, not between the two fingers**. The previous diagnosis centered on vertex82 (shown in the inter-finger region in the new side view), so its target does not match the user's symptom. Retract attribution of the user's rear-of-finger defect to the vertex82 buckling mechanism, and retract using vertex82 damping/friction results to judge that defect. Array equality, arithmetic checks and measured trajectories remain valid for their explicitly sampled quantities, but they do not establish the cause or resolution of the requested anomaly. The affected-region identification and visual diagnosis must be redone before further parameter conclusions. VISUAL-03 remains open. The video-review checklist below is not completed acceptance of the correct region.

2026-10-12 video-review follow-up (user: “我怎么没看到拱起？视频不全”).
- [ ] Replace the inadvertently truncated144-frame comparison with all480frames of the tested interval.
- [ ] Show the first clamp from a clearer shared camera, with slow playback and an explicitly labeled cloth-only diagnostic view; verify rendered frames before reporting visible bulging.

2026-10-12 material/friction follow-up (user: “你说咋办 我怎么知道是不是你这个材料设置的问题”“或者有没有可能是摩擦力的问题？你查查”).
- [x] Evaluate material damping separately at unchanged friction/elasticity, including provenance and grasp retention (user: “或者就是材料阻尼有问题”).
- [x] Compare actual old/current material arrays and friction settings, including inherited parameter provenance.
- [x] Independently check native friction force, Coulomb limit, slip and history at first clamp.
- [x] Run isolated mesh/ground friction interventions with fixed material and controls; report causal limits, preserving production.

Evidence: `results/clamp-friction-20261012/` contains five144-frame replays, actual slot/plane traces, independent force reconstruction, and restored outer-history probes. `results/clamp-damping-20261012/` contains five480-frame damping-only replays, provenance, verification,7passing material API tests, and same-camera `comparison.mp4` / `comparison-0144.png`. `check.py` verifies142production source hashes and installed artifact manifest unchanged; reference/pulse replay and each restored shadow replay remain bitwise exact. No production code/config or material/friction setting was adopted.

Actual old/current membrane, bending, rest geometry and mass arrays are identical. Mesh friction remains1.6 and plane friction0.7. Damping ratios are membrane6.66666665e-7s and bending4.99999987e-6s. Recovery from the original cm-unit independent-finger model confirms these ratios; converting length units does not scale a time ratio. Its recovered plate rigidity7.11111e-5Nm yields the fold value3.55555e-5Nm after the documented half stiffness. The ancestral high-stiffness profile scales membrane elasticity2× and bending elasticity100× while retaining absolute damping (`scripts/grasp_input.py`), explaining the small inherited damping times. This provenance is not physical calibration; it does not prove suitable fabric behavior.

Friction interventions on the single-seed case, all other physical settings fixed, frame144 vertex82 heights: original7.73998mm, mesh mu0 gives0.72263mm, ground mu0 gives9.97581mm, mesh mu0.8 gives9.76600mm. **User correctly rejected friction removal as a fix: it removes grasp capability and changes the applied loading.** It also changes tangential solver curvature and self-contact friction. Thus these experiments establish sensitivity/participation only, not a friction implementation defect. At the sampled onset the reference and pulse have no loaded self-contact rows. Pulse frame128/outer19 has near-patch finger tangent resultant[10.717,-15.148,0.196]N and opposing ground tangent[-10.688,14.932,0]N, with finger normal resultant z=-43.824N. The old reference has similar opposed loads, so their existence alone does not explain the regression.

Independent FP64 evaluation of80sampled states matches native mesh response within4.770e-5N; Coulomb excess<=5.44e-7N and physical-prior relative-position discrepancy<=2.18e-8m. Actual endpoint AL updates separately match the formula within5e-5N. This checks sampled force projection/prior/update arithmetic, not every persistence transition or converged friction complementarity. Some tangent forces do positive relative work at finite budget. At pulse frame144, the last outer endpoint has net+83.65microJ and positive-only96.38microJ;280additional restored shadow outers give net-236.03microJ and positive-only5.54microJ. Atframe128positive work does not uniformly disappear, and dual changes remain nonzero. Do not call this a proven sign error or claim convergence; finite AL/contact-history effects remain unresolved. All shadow states are restored and original20×5 trajectories verified exact.

Damping-only comparisons keep original friction, elastic stiffness, mass, controller,dt and20×5RF. Larger values are the already documented ordinary-cloth settings membrane0.001s and bending0.01s (about1500×/2000× fold damping); they are diagnostic, not calibrated recommendations.

| Damping variation | Vertex82 height at144, mm | Max height within5cm, mm | First transport max hand-relative patch drift, mm |
| --- | ---: | ---: | ---: |
| Original single-seed pulse |7.740|8.408|not rerun beyond144in this comparison|
| Zero both, same pulse operation |0.199|7.890|2.889|
| Membrane only increased |2.622|10.538|6.122|
| Bending only increased |8.777|8.777|11.908|
| Both increased, pulse |8.618|8.618|7.027|
| Both increased, no pulse |9.643|9.643|12.487|

All five damping replays remain finite and pass the existing first-transport no-early-release gate fromframes180–420 (patch diameter26.163mm); this gate is not complete visual acceptance. The rendered original/pulse/both-increased comparison shows a local inter-finger shape difference; it does not assess the user-identified rear-of-one-finger bulge. Zero damping changes which vertices rise; its low vertex82 height must not be reported as removal of the bulge. These results only describe the measured inter-finger region and do not establish whether damping changes affect the user-identified defect, but do not exclude constitutive/damping discretization or material calibration errors. VISUAL-03 stays open; friction history/convergence and compression loading still require a validated explanation/remedy, with real grasp preserved.

2026-10-12 amplification follow-up (user: “找”): continue the unresolved diagnosis under the isolated clamp contract.
- [x] Measure where the growing first-clamp displacement comes from, separating contact response, material response and frozen solver effects.
- [x] Test the identified amplification mechanism on matched frozen inputs or controlled replay, preserving production and physical settings.
- [x] Record the actual evidence and remaining limits; do not equate reproducing one old trajectory with robustness.

Amplification identified: compression-induced out-of-plane buckling is present in the **accepted-reference trajectory as well as the single-seed-pulse trajectory**. Evidence directory `results/clamp-amplification-20261012/` contains reproducible `frozen.py`, `forces.py`, `curvature.py`, `mode_components.py`, `gain.py`, `check.py`, raw NPZ states, JSON and logs. Physical replay remains20×5RF,dt1/120. Additional iterations and perturbations are restored shadow calculations only; both continued trajectories match their saved controls bitwise through144frames. No production algorithm, material, controller or installed artifact changed;142source hashes and the artifact manifest checked unchanged.

Eighteen frozen systems (both trajectories; frames128/130/132, outers1/2/19, zero-based) were solved with5/20/100 actions while holding the operator/RHS/history fixed. Near-converged linear solutions still propose upward motion: for example pulse frame130/outer19, vertex82 dz=0.13047mm at5 actions and0.12628mm at100, while recomputed soft residual falls0.0127701→1.295e-7N. Increasing frozen linear accuracy does not eliminate that upward direction. This is not an increased-budget physical trajectory test and does not prove all finite-budget effects irrelevant.

An independent FP64 energy-gradient oracle separates membrane, metric damping, bending, bending damping and inertia; direct stored mesh responses and the plane law complete the force. All18 native soft RHS comparisons have maximum component error<=7.858e-7N. At pulse frame130/outer19, vertex82 receives membrane z-force+0.013826N, bending+0.001718N and inertia-0.000325N; its direct mesh and ground forces are zero. Thus the local rise is driven by deformation forces, not a direct erroneous fingertip force on that vertex. Neighboring contacts remain the source of the imposed compression and are not removed from the actual simulation.

Atframe128/outer19, restrict small vertical perturbations to lifted nearby vertices with no nonzero mesh-contact weight and no active ground force, freezing all other coordinates. Independent differentiation of the unchanged physical energy gives a negative-curvature mode. The most compressed nearby triangle has vertices[3,4,44] and principal stretch0.92271(control) /0.93272(pulse), about7.7% /6.7% compression. This is exact force/energy curvature, **not** the deliberately positive production membrane tangent approximation.

| Local mode curvature, N/m | Accepted-reference control | Single-seed pulse |
| --- | ---: | ---: |
| Membrane | -32.91453 | -26.50262 |
| Bending | +7.67430 | +7.16721 |
| Inertia | +0.21343 | +0.21662 |
| Damping combined | +0.00291 | +0.00323 |
| Total | **-25.02389** | **-19.11556** |

Signed1micrometre force finite differences agree with the differentiated curvature within8.1e-6N/m. Native RHS evaluations at plus/minus1micrometre and0.1micrometre perturbations independently reproduce the destabilizing slopes within0.004N/m. All selected vertices have zero direct mesh/ground force; the negative curvature survives bending and inertia, so these coordinates supply a feasible local buckling direction rather than merely a negative membrane term overwhelmed by other restoring terms.

Controlled native map check: start from the exact same frozen state/history/contact geometry, apply either sign of the mode perturbation, reassemble the production system, solve, execute the actual outer finish and DAT, and compare the accepted positions projected onto the mode. Control perturbation gain is1.08904 at5 actions and1.09428 at100; pulse gains1.07711 and1.07543. Results agree at0.1micrometre scale. DAT factors are exactly1 on every selected vertex in every probe, and accepted/proposed projections agree. Hence one native outer update actually amplifies the perturbation by roughly7.5–9.4% at this state, even with a much more accurate frozen linear solve and after geometric acceptance. Raw storage snapshots restore every shadow probe; both original continued trajectories remain bitwise exact.

Interpretation: the cloth is locally compressed beyond the bending/inertia restoring resistance, so small out-of-plane differences are reinforced and lead to different subsequent folded shapes. The old accepted trajectory also passes through this unstable state; matching its arithmetic does not certify robustness. FP64 and positive approximate tangent blocks do not remove the underlying negative curvature of the unchanged force law. These probes establish an amplification mechanism, not a proof that the complete contact implementation is correct, that either final shape is a unique physical solution, or that an untested material/solver change is a remedy. VISUAL-03 remains open for a validated robust solution and the contacting-capsule failure.

2026-10-12 first-divergence follow-up (user: “查”, after FP64 still bulges). Diagnosis remains isolated under `contracts/franka-clamp-diagnostic.md`; preserve production and physical settings.
- [x] Reproduce corrected and faulty trajectories with identical saved controls and identify the first differing stage.
- [x] Trace the first visible-growth interval through solver proposal, DAT acceptance and contact state; distinguish rounding-sized seeds from the mechanism amplifying them.
- [x] Verify any causal attribution with a controlled replay and report unresolved limitations without claiming a fix.

Evidence: `results/clamp-divergence-20261012/summary.json`, per-outer traces, `single-seed-pulse/event.json`, and `single-seed-comparison.mp4`. `check.py` verifies both full traced replays match their saved corrected/faulty trajectories bitwise through132frames, switched prefixes match their source states, the pulse reproduces bitwise twice, and142production source hashes plus the installed artifact manifest remain unchanged. All runs preserve the same model, controls,20×5RF anddt1/120.

The first difference is frame1, outer2 (zero-based): refresh/initialization inputs agree exactly, but solver output differs by1.45519e-10m in the compact displacement. No mesh contact rows exist then; every DAT factor is1. RF seed curvature/seed coefficient differ at rounding scale. Through outer4 the soft trial and soft RHS remain identical while differences appear first in body poses/RHS. At outer5 the maximum rigid RHS difference is0.0298023 with body-pose difference5.96e-8; at outer7 it is0.36039. Soft motion subsequently diverges through the shared finite-budget solver. This localizes an amplification route before cloth/robot contact, but does not by itself prove a wrong joint law or RF recurrence. All diagnostics remain zero; identical contact keys alone do not certify all later contact-history behavior.

Controlled counterfactuals, same cloth vertex82 atframe144:

| Arithmetic selection | Height (mm) |
| --- | ---: |
| Current production throughout, reproducing old reference |0.66230 |
| Faulty only onframe1, production fromframe2 onward |9.64290 |
| Production throughframe127, faulty fromframe128 onward |0.27740 |
| Production everywhere except one interleaved RF seed reduction onframe1/outer2 |7.73998 |

The last experiment is the decisive minimal intervention: exactly one call to `tile_local_rf.rf_reduce_program(seed, bodies=True)` changes; the same input partials give curvature0.9085546135902405→0.9085546731948853 (+1ULP) and seed coefficient0.22583623230457306→0.22583621740341187 (-1ULP). All other scalars and all later kernels use production. The resulting first-clamp local bulge is visible in the matched frame144 render, and a second run with a shadow baseline reduction on cloned inputs reproduces the trajectory exactly. Restoring the old ordering therefore reproduces an accepted trajectory but does not establish robustness to rounding-sized perturbations. The previous blanket statement that native first-clamp bulging was fixed is superseded by this narrower conclusion.

Atframe128/outer2, the faulty vertex82 upward proposal is0.22603mm versus0.01467mm for the accepted trajectory, and its DAT factor is1 in both. Thus this point's rise is already in the solver proposal, not introduced by direct truncation of that point; constraints on nearby vertices/bodies still differ and are not excluded as an indirect influence. A nearby finger-tip/triangle pair (key0,1944,4) has edge support in the accepted run but interior-face support in the faulty run. Independent FP64 closest-point checks on sampled states124–132 agree with the reported normals (minimum dot0.999999923); the differing normals here follow different geometry rather than an demonstrated incorrect normal calculation. This check is not a global contact-law or persistence proof.

Conclusion scope of the initial divergence study: a single rounding-sized seed perturbation is sufficient to produce the visible failure under otherwise current production code. The subsequent amplification study above identifies a feasible compression-driven buckling mode and measures its growth through the native solver/DAT. A validated robust remedy remains unresolved. Keep VISUAL-03 open for native robustness as well as the contacting-capsule failure; no production change is adopted by this diagnosis.

2026-10-12 FP64 follow-up: user requests “跑一次fp64 看他有没有拱起”. Isolated trajectory experiment under contracts/franka-clamp-diagnostic.md; no production changes.
- [x] Establish and verify FP64 execution/storage coverage with original scene, controls,20×5RF anddt1/120.
- [x] Run through first closure/preload, record first180frames and geometric checks.
- [x] Render matched close-up comparison and report whether bulging occurs, including precision-scope limitations.

FP64 result: the finger-local bulge remains visible. Evidence is `results/fp64-clamp-20261012/`: `verification.json`, `provenance.json`, `comparison.mp4`, and matched close-ups at frames120/128/140/144/180. At frame144 the same cloth vertex82 has height0.66230mm in the accepted old20×5 run,9.98324mm in the faulty FP32 run, and8.82398mm in FP64; at frame140 the values are0.30016/8.81559/6.36460mm. The rendered close-ups confirm a raised local fold in FP64 as well as faulty FP32. Increasing precision alone did not remove this defect; attributing it simply to FP32 rounding or declaring one arithmetic order inherently more robust is unsupported. This does not identify the first causal transition or close VISUAL-03.

The diagnostic runs the known-bulging pre-correction rules: interleaved RF seed reduction, cached K(Jp), and unconditional original DAT publication margin, retaining the adopted old-normal/new-tangent definition. It is not an FP64 run of the currently corrected production rules. Initial positions/poses and all saved controls match the faulty comparison exactly;20×5RF,dt1/120,scene/material/friction are preserved. All181 saved states are finite, with q/pose stored as float64. All136 compiled kernels have double floating tensor parameters and no float pointer parameters; dynamic material/contact/PCG/RF/body/DAT physical storage and computation are promoted. Some branch-selected literal thresholds in unused legacy DAT kernels remain local float values, so this is not a claim that every generated instruction is FP64.

Precision-port limitations: integer carriers were widened to preserve double bit representations, with original32-bit support hash arithmetic explicitly retained. Existing per-leaf BVH bounds updates replace warp aggregation because CUDA integer warp min is32-bit only; bounds formulas and acceptance rules are retained, but execution scheduling is therefore not identical. Private TileLang template overloads provide64-bit integer atomics with the same semantics. No production source or installed artifact was edited; source hashes and the installed manifest match the preceding numerical-order evidence. `source-manifest.json` records current production originals; `provenance.json` separately identifies the three actual archived contact/action source inputs. Run preparation/compilation failures are retained as logs. These caveats prevent treating this as a strict precision-only bitwise scheduling experiment, but the completed FP64 trajectory directly demonstrates persistent bulging.

2026-10-12 numerical-order follow-up (user: “肯定有一个顺序更稳”“你去看看”): diagnosis only; production is held fixed.
- [x] Compare adjacent/padded and interleaved RF reductions on identical saved partials against FP64, including seed-division amplification and cancellation.
- [x] Compare relative-direction and pre-multiplied contact caching on identical contact inputs against FP64; inspect action error, symmetry and curvature.
- [x] Assess what the frozen-input evidence establishes about solver robustness, separately from old-video reproduction and DAT budget changes. Record limits rather than infer universal stability from one trajectory.
References: contracts/local-only-pcg.md, contracts/local-pcg-residual-forwarding.md, math/residual-forwarding-experiment.md; preserve the current physical inputs and20×5 budget.

Numerical-order findings: `results/numerical-order-20261012/summary.json` contains source hashes and all summaries. Production source/artifacts were not changed. Both real RF reduction implementations ran on the exact same saved FP32 partials, compared to their FP64 sums/quotient:95unique nonzero real inputs, adjacent/padded closer27, interleaved closer30, ties38. Alpha relative-error p99=1.904e-7 versus2.132e-7; actual curvature cancellation factor at most1.93. Across800 signed-numerator dynamic-range tests, adjacent wins272, interleaved313, ties215; no uniform accuracy winner. This isolates reduction error and does not pretend FP64 summation repairs earlier errors in the partials.

Captured2190active contact/action samples from frame88/140/180, outers1/3/7/19, five directions each. CUDA expressions reproduce each caching scheme's soft-corner tangent contraction on identical stored Jp, weights and NN; FP64 reference evaluates the same rounded inputs. Relative-direction caching wins1000, pre-multiplied K(Jp) wins1131, ties59. RMS absolute errors2.429e-8 and2.072e-8 respectively; maximum2.740e-7 and2.408e-7. With random directions on the same contacts, neither uniformly dominates. These isolated contractions do not include all CSR accumulation or rigid transforms; the full-path test below covers their net solver effect.

For438distinct contact coefficient sets, basis-action symmetry defects relative to block norm stay below9.89e-8 (relative-direction) and7.49e-8 (pre-multiplied). Small negative eigenvalues exist in rank-deficient blocks even in FP64 evaluation of the stored FP32 NN, because separately rounded normal outer products need not remain exactly positive semidefinite. Minimum relative eigenvalues: -3.34e-8 / -4.98e-8 / -2.26e-8 for the two contractions / FP64 stored-coefficient reference. No sample exceeds the diagnostic1e-6 block-scale threshold. This threshold is reporting only; no production tolerance or mathematical PSD claim was changed. These observations do not establish the cause of visible bulging.

Frozen-system verification: same12initialized native systems, same RHS/preconditioner/history and five matrix actions. RF swap only: adjacent has smaller recomputed residual in7, interleaved2, ties3; maximum relative residual difference9.673e-7. Contact swap only: swap the archived pre-multiplied producer and every soft/body action consumer together while keeping current RF/initialization. Relative-direction wins5, pre-multiplied7; maximum relative residual difference1.016e-6. Recomputed residual uses the common current production FP32 operator with FP64 subtraction/norm, not an independent FP64 full-system operator. Zeroing only mesh-contact tangent coefficients gives bitwise identical full actions between the two libraries for every frozen system, checking that other material/body computations were not changed. All diagnostics remain zero. Restoring saved scratch and executing the production solve leaves checkpoints87/88/140/180 bitwise identical to `final-control`.

Conclusion: restoring legacy arithmetic demonstrably restores the accepted first-clamp trajectory, but these tests do not support a generally more accurate or more stable old ordering. The pre-multiplied contact arithmetic is slightly more accurate on average in this sample. Neither frozen solve shows an order-of-magnitude convergence deterioration; residual changes are about one part per million. The large trajectory difference therefore cannot be cited as proof of a worse linear arithmetic implementation. Amplification through changing contact/deformation/acceptance decisions remains a hypothesis requiring a first-transition trace; DAT budget changes must be analyzed separately. VISUAL-03 and the actual contacting-capsule failure remain open.

Reproduction: run `compare_seed.py`, `capture_frozen.py`, `compare_contact.py`, `compare_frozen_contact.py` in the evidence directory using `.venv/bin/python` from repository root. Only diagnostic RF kernels are compiled through TileLang; scenarios consume installed AOT operators, and contact comparison uses isolated `contact_order.cu` compiled with `nvcc -O3 -arch=sm_89 --fmad=true -shared -Xcompiler -fPIC`. Early diagnostic harness failures (slot-response lookup, BoundKernel adaptation, architecture selection) were fixed without production adapters; final logs and JSON refer to completed runs.

Historical status before the comprehensive audit (interpret only with AUDIT-01–18 above): production matches the user's old20×5 reference bitwise through frame243 and passes native two-fold transport, but the new single-seed perturbation above reintroduces first-clamp bulging; native robustness is unresolved. Far capsules leave all cloth positions/body poses/controls identical. Actual contacting capsules still fail the second grasp, so VISUAL-03 remains open for both issues. Earlier completed runs below are historical evidence, not robust acceptance. Production reference evidence: `results/production-old-normal-20261012/verification-final.json` and `final-grip-comparison.mp4`; latest sensitivity evidence: `results/clamp-divergence-20261012/summary.json`.

2026-10-11 user request: “我需要测试如果使用coacd把franka转化成凸体之后的性能”.

- [x] Offline CoACD conversion of the current Franka collision meshes, retaining body frames, mass, inertia, joints and rendering surfaces.
- [x] Compare the original triangle and prepared convex representations at grid45, dt=1/120, 20×5 RF, W1/W8.
- [x] Validate complete 420-frame grasp trajectories and report failures honestly.
- [x] Measure matched full-step GPU time, geometry counts and memory; preserve commands and raw evidence.

Use the mathematical-algorithm-development skill. This request authorizes a benchmark and isolated fixture, not solver changes or production adoption. Read contracts/primitive-geometry.md, contracts/franka-cloth-grasp.md, contracts/vocabulary.md and math/dual-state-dat.md. Original mesh path remains the benchmark control.

Preparation uses installed CoACD 1.0.11, seed0, real_metric=True, threshold=0.0005m (the scene contact radius), other defaults, no hull-count limit or decimation. Split disconnected source surfaces before decomposition so fixed merged links and finger pads remain separate solids. Preserve and report every input component and output hull. Official API reference: https://github.com/SarahWeiii/CoACD .

The current Panda collision asset is already simplified: 528 triangles in 10 bodies, with disconnected hand/finger components. This experiment measures conversion of that exact collision asset, not a different visual mesh.

## Preparation and initial validation

Original triangle W1/W8 full420 tests passed. CoACD5mm (real metric, seed0, OMP_NUM_THREADS=4) completed: 20 convex pieces replace528 rigid triangles. Both finger bodies retain4 pieces; nearest input/output vertex deviation is only2.1μm. Body mass/inertia/poses and cloth material arrays match exactly. Scene collision leaves4400→3892, collision edges6688→5896; capacity remains65536.

The optional0.5mm trial was interrupted: unrestricted OpenMP used about3minutes without finishing the first body; a4-thread retry still had no first-body result after about2minutes. No complete0.5mm asset or performance claim is made. Use the complete5mm artifact for this benchmark, and exclude all offline preparation/CPU activity from GPU timing.

CoACD5mm W1 completes420 frames but fails the grasp: hold patch height3.53–5.24mm and both finger loads0, versus mesh232.6–236.5mm with bilateral load. This is a failed scenario, not a speedup. Investigation remains diagnostic; no solver or control changes authorized by this benchmark.

CoACD5mm W8 subsequently passes the full420-frame hold check in all8 worlds: minimum patch height0.238826m, minimum finger loads1.42756/1.72978N. Native W8 minimum height0.231432m and loads0.304065/0.854980N. Thus the W1 failure is configuration-sensitive and must be reported separately; do not generalize it to W8 or attribute it to CoACD approximation without further evidence.


## Final measurements

RTX4060 Laptop GPU, grid45, dt1/120,20×5 RF, physical frame144. Nsight graph duration,7 restored repeats, median; W8 measures the complete eight-world batch. All timing runs used the same existing precompiled460-artifact library, with compiler imports and subprocess creation forbidden by the test runner. No production source or kernel artifact was changed during this benchmark (source hashes checked against the preceding validation index).

| Configuration | Triangle mesh | CoACD20 hulls | Time ratio |420-frame grasp |
| --- | --- | --- | --- | --- |
| W1 |7.398ms |33.018ms |4.46× | mesh passes; CoACD fails, reproduced |
| W8 |16.660ms |65.145ms |3.91× | both pass in all8 worlds |

Allocated GPU memory at measurement: W1 140.78→158.57MiB; W8 1112.29→1244.83MiB. Contact counts at measured frame: W1 38→58, W8 74→46 per world. The two representations follow different physical trajectories; these are matched-input scene measurements, not identical-contact microbenchmarks. W1's failed grasp must not be treated as an equivalent simulation. No attribution to a specific kernel or the CoACD algorithm follows from whole-step timing alone.

The complete5mm asset took1.652s offline with4 OpenMP threads. Its parameter threshold is not a certified global Hausdorff bound. Geometry audit and input equality results are saved separately. Only this20-piece configuration was fully tested; this does not establish performance for all decomposition settings or dense visual meshes.

### Open finding

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| COACD-01 | P1 | CoACD grasp fails in previously tested configurations | geometry-only/final/coacd-w1.json and coacd-w8.json now pass420frames without control/budget changes | Geometry-only withdrawal and unbiased exact-tie support verified for this scene | done | y: 收回 |

The requested conversion/benchmark is complete. The new scenario exposes an unresolved correctness/robustness discrepancy; this is not a production-adoption approval or claim of successful W1 integration. No solver fix was included in this measurement task.

## Reproduction and evidence

All artifacts are in `results/franka-coacd/`: geometry-5mm.json, source-geometry.json, geometry-audit-5mm.json, input-comparison-5mm.json, comparison.json, full grasp JSON/logs, and four Nsight reports/SQLite/timing JSON files. The original profiler's NVTX label is `measure/mesh` for both runs because the same profiler is reused; filenames and experiment JSON identify the actual geometry.

```sh
OMP_NUM_THREADS=4 .venv/bin/python tests/performance/franka_coacd.py prepare --threshold 0.005 --geometry results/franka-coacd/geometry-5mm.json
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/performance/franka_coacd.py grasp --geometry results/franka-coacd/geometry-5mm.json --worlds 8 --output results/franka-coacd/coacd-5mm-grasp-w8.json
PYTHONPATH=src nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=graph --force-overwrite=true -o results/franka-coacd/coacd-w8 .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/performance/franka_coacd.py profile --geometry results/franka-coacd/geometry-5mm.json --worlds 8 --frame 144 --repeats 7 --host-snapshot --output results/franka-coacd/coacd-w8.json
nsys export --type sqlite --force-overwrite=true --output results/franka-coacd/coacd-w8.sqlite results/franka-coacd/coacd-w8.nsys-rep
.venv/bin/python tests/performance/nsys_graph_times.py results/franka-coacd/coacd-w8.sqlite
```

For W1 change `--worlds` and output names. For the mesh control use `tests/robot/check_franka_grasp.py` or `tests/performance/profile_franka.py` directly without the CoACD fixture. W1 CoACD's full-grasp command intentionally exits nonzero on the failed acceptance; its complete measurements and failure report are retained.

## 2026-10-11 follow-up: baseline and slowdown diagnosis

User: “0.三角片旧速度为6.5左右 1.定位凸体超慢原因”.

- [x] Reconcile the stated~6.5ms triangle baseline with the measured backend/method.
- [x] Attribute the convex slowdown to measured stages and specific operations.
- [x] Check candidate workload and geometry costs; separate measured facts from hypotheses.

This follow-up authorizes diagnosis and instrumentation only. Keep production solver and geometry unchanged. Reuse the exact5mm/20-hull asset and frame144. Relevant evidence: burst-recovery.md (BSR+burst6.424ms), primitive-handoff.md, primitive-geometry contract and DAT/search contracts already inspected in this task.

### Baseline correction

The user's~6.5ms is supported by `docs/records/burst-recovery.md`: accepted BSR+burst full-frame144 replay **6.424ms** (CUDA events,5 restores); indexed128 variant6.908ms. The preceding CoACD comparison used ordinary dual-state PCG, not that accepted fastest backend. Its7.398ms mesh control remains a valid same-backend diagnostic control, but must not be presented as the user's fastest triangle baseline. No new BSR timing or production BSR installation was performed in this diagnostic turn.

### Measured attribution

`diagnose_franka.py` advances the unchanged graph to frame143, preserves the same saved state, then measures3 restored eager steps under per-operation NVTX. GPU kernel durations are attributed through launch correlation; CPU tracing gaps are excluded. These sums diagnose stages and are not interchangeable with graph wall-time measurements.

| W1 GPU kernel sum per physical step | mesh ms | CoACD ms |
| --- | ---: | ---: |
| all contact refresh |0.487|17.638|
| of which new-contact geometry |0.090|15.205|
| of which persistent geometry |0.074|1.640|
| all DAT/search |2.686|8.414|
| of which VT search |0.517|3.682|
| of which VT DAT geometry |0.213|2.950|
| local PCG |3.206|3.383|
| all kernels |7.380|30.544|

Thus contact refresh plus DAT/search account for~98.8% of the extra kernel time. W8 confirms the same locations: new-contact geometry21.976ms, VT DAT geometry14.770ms, VT search4.045ms; local PCG8.465ms. W8 total kernel sum58.538ms, a different timing mode from the65.145ms graph measurement.

### Causes, with workload and controlled replay evidence

1. **Over-expanded shape bounds.** `primitive.py:336–358` takes the maximum hull-vertex radius about the BODY origin, then adds the distance of an arbitrary routing vertex from that origin. `retained_dat/tile_spatial.py:78–101` expands each axis by this same radius. These are safe but very loose cubes, not the convex shape's tight bounds. In the captured frame, median bound volume is75.3× the true anchor AABB, maximum913.6×. The base alone has0.258m half-width and sends1163 candidates; shape7 sends1735. Across20 physical refreshes, mesh visits326VT+1796EE=2122 candidate rows, CoACD87038VT+166EE=87204 (**41.1×**).
2. **Far candidates execute expensive geometry anyway.** `tile_contact_geometry.py:303–354` performs full GJK and then `polygon_contacts` for every successful separated pair; the contact-margin test occurs only afterward atline362. The first convex refresh has4413 pairs, only29 within the1mm margin,4333 more than1cm away,3627 more than5cm away. All4413 report successful GJK and therefore reach polygon clipping. GJK mean4.26 iterations/max10: hitting the64-iteration cap is not the explanation. The existing persistent slots are also rediscovered by that path; same-pair manifold work is repeated per retained feature in `tile_contact_persistence.py:184–200` (secondary overhead, not independently ablated).
3. **Too little parallel work for the heavier geometry.** `kernel_api.py:797` still supplies4 blocks for this2323-point scene. Nsight confirms4×128threads for physical geometry, now255 registers/thread versus76 for native triangles. The same4413-pair compiled kernel, same inputs and sorted output records, measured through Nsight graph replay:4blocks1.014ms,8blocks0.618ms,16blocks0.420ms,32blocks0.351ms,64blocks0.246ms,128blocks0.240ms. No production choice was changed.

A second isolated replay prunes only candidate pairs separated by the **true current-anchor AABB**, on CPU, before invoking the identical compiled physical geometry kernel.4413→31 pairs; sorted86 output records (46 preexisting +40 newly staged) match the unpruned run bit-for-bit. With4 blocks the kernel falls1.014→0.127ms. This excludes CPU pruning cost and is **not** a full-step speed claim or a safe replacement for swept DAT coverage. A production correction must retain complete motion/rotation bounds. Merely increasing blocks still leaves the oversized candidate workload.

### Findings and proposed correction order

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| COACD-02 | P1 | Loose routing-point bounds multiply convex candidates | tight-bounds/validation.json;160 sampled swept paths; geometry-only/final W1/W8 grasp pass | Actual swept shape bounds retained; scenario acceptance now passes | done | y |
| COACD-03 | P1 | Far pairs execute convex face clipping | polygon_contacts and its module removed by geometry-only withdrawal | Remove the extra clipping route | done | y: 收回 |
| COACD-04 | P2 | Heavy convex response uses only4 blocks,255 registers/thread | jobs.timing.json and identical output signatures; kernel_api.py:797 | After removing excess work, size existing-kernel parallelism to the real workload; no new pipeline | open | |

Root-cause diagnosis is complete; these implementation problems remain unfixed. No solver/geometry production file or installed kernel artifact changed. The W1 grasp failure remains COACD-01; performance evidence does not diagnose or resolve it. Correction priority: shape bounds, early contact-distance rejection, then existing kernel parallelism. No independent shape manager, queue, solver or additional algorithm stage is needed by these proposals.

### Diagnostic reproduction

```sh
PYTHONPATH=src nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o results/franka-coacd/diagnosis/coacd-stages .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/performance/diagnose_franka.py --geometry results/franka-coacd/geometry-5mm.json --worlds 1 --frame 144 --repeats 3 --host-snapshot --output results/franka-coacd/diagnosis/coacd-stages.json
# Export as SQLite, then:
.venv/bin/python tests/performance/nsys_operation_times.py results/franka-coacd/diagnosis/coacd-stages.sqlite
# Separate synchronizing census, never used for timing:
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/performance/diagnose_franka.py --counts --geometry results/franka-coacd/geometry-5mm.json --worlds 1 --frame 144 --repeats 1 --host-snapshot --output results/franka-coacd/diagnosis/coacd-counts.json
# Read-only diagnostic macro, explicit compiler use outside production:
PYTHONPATH=src VERTEX_KERNEL_MODE=development .venv/bin/python tests/performance/inspect_convex_candidates.py results/franka-coacd/diagnosis/coacd-counts.geometry.pt --output results/franka-coacd/diagnosis/distances.json
# Profile the frozen native geometry call with --cuda-graph-trace=graph:
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/performance/replay_contact_geometry.py results/franka-coacd/diagnosis/coacd-counts.geometry.pt --output results/franka-coacd/diagnosis/jobs.json
# Add --tight-aabb for the CPU-pruned diagnostic; CPU pruning time is excluded.
```

Raw reports: `results/franka-coacd/diagnosis/`. Native production profiling/replays enforce zero compiler imports/subprocesses. The GJK statistics kernel alone is compiled explicitly for diagnosis. Ruff and diff whitespace checks passed.


### Authorized bounds correction (2026-10-11)

User clarified “不允许凸体这么多”: **“候选检查：消除包围盒过松造成的冗余”**.
Keep the existing 20 convex pieces. Correct geometry bounds inside the retained
search and its existing coverage guard; preserve native triangle arithmetic and
scheduling, body pose ownership, DAT law and candidate/contact lifecycle.

- [x] Replace routing-point cubes with actual shape support bounds, conservatively covering the full proposed rigid motion.
- [x] Validate swept coverage and cache invalidation under rotation, including stationary routing points.
- [x] Run primitive swept-motion/coverage/rotation, convex W8 reset/replay and original triangle regressions.
- [x] Repeat CoACD W1/W8 grasp, candidate census and comparable full-step timing.
- [ ] Pass CoACD W1/W8 full grasp acceptance: W1 passes, W8 fails; correction is not fully accepted.

COACD-02 is authorized. It remains open pending full scenario acceptance; COACD-01, COACD-03 and COACD-04 remain open.


### Bounds implementation and verification

The existing coverage guard computes world-axis support extrema and extends them
by the existing whole-shape directional motion bound, including angular
curvature and outward rounding. It latches six geometric bounds in the existing
search-delta workspace. The existing refit/grow/query programs consume them.
Expansion beyond cached slack invalidates shape coverage even when its routing
point stays fixed. Pose and motion are aliases of existing rigid state. No extra
kernel stage, BVH, candidate queue, solver, iteration, control retuning or shape
count change was introduced. The old scalar extent remains only as a conservative
projection allowance in existing pair-axis filters, not as the BVH/query AABB.
Native triangle arithmetic remains specialized without the analytic bounds work.

Offline build:70 affected operation variants. The initial analytic guard compile
hit TileLang's const-pointer-to-void alias generation; using the same read/write
view convention as adjacent geometry code fixed compilation without data writes.
All runtime checks below prohibit compiler imports and compilation subprocesses;
the exhaustive GJK oracle alone is explicitly compiled as a diagnostic.

Verification:

- `check_primitive_bounds.py`:160 paths,51 independent support samples/path,
  sphere/offset sphere, box, capsule, cylinder and convex, two nonidentical worlds;
  minimum outward reserve7.616µm; static bounds tight; stationary-proxy rotation
  invalidates cache; identical proposals reuse it.
- Existing primitive coverage:W8, triangle interiors, shape/shape and isolated
  points, retire/rebirth and explicit overflow/invalid-geometry failures pass.
- Existing40rad/s primitive rotation test passes; minimum plane gap1.99966mm.
- Convex pair W8,30frames, reset/replay passes with zero drift.
- Native triangle Franka W1/W8 full420frames passes; **all121 hold samples/world
  equal the pre-change outputs exactly**, including both finger loads.
- Exhaustive captured-anchor shape/cloth oracle:77440 pairs each. W1 frame144:
 34 contacts within margin, zero missing. W8 frame330,world0:8 near contacts,
 zero missing. All distances separating/valid. All8 W8 trajectories were equal.
 These two snapshots do not prove absence of a missed pair at every earlier
 trajectory state, and do not diagnose the remaining grasp failure.

At frame144,20 physical refreshes, CoACD candidate visits:

| | before | after |
| --- | ---: | ---: |
| VT (shape-dominated) |87038|1281|
| EE |166|2506|
| total |87204|3787|

Total work drops95.66%; VT drops98.53%. The tight-bounds trajectory differs from
the previous candidate-heavy trajectory, so these are full-case
workloads at the same selected frame, not identical-state output equivalence.

Nsight full-graph median, frame144,7 restored replays, ordinary PCG/RF in both runs:

| worlds | convex before ms | convex after ms | native triangles rerun ms |
| ---: | ---: | ---: | ---: |
|1|33.018|15.223|7.689|
|8|65.145|25.157|15.654|

W8 is whole-batch time. This is not a comparison against the historical6.424ms
BSR result. The original triangle BSR+burst complete-frame replay was separately
rerun with a fresh snapshot: all coverage/replay checks pass, native tape exact,
indexed128 and BSR final states identical. CUDA-event medians5repeats: native
9.876ms, BSR7.536ms, indexed128+BSR6.333ms. This is a different timing method and
retains the previously documented frame-replay scope, not full burst trajectory.

CoACD grasp outcome: W1 now passes420frames (minimum hold height0.233909m,
minimum bilateral loads1.549/2.069N); W8 now loses the cloth (minimum0.006978m,
loads fall to zero). Before this correction W1 failed and W8 passed. Keep
COACD-01 open as batch-sensitive CoACD grasp instability; **do not claim this
bounds correction fully accepted or the grasp issue solved**. The current
candidate completeness tests pass, but the first trajectory divergence still
needs diagnosis. No changes were made to contact clipping or kernel scheduling
(COACD-03/04).

Raw reports, logs, source hashes and installed-artifact hash:
`results/franka-coacd/tight-bounds/validation.json` and neighboring files.
Ruff and whitespace checks pass.

### 2026-10-11 continuation: remaining candidates and grasp bug

User rejected the previous partial outcome: “这候选还是远远大于旧三角片 而且还有bug”. Continue the authorized correction inside geometry/DAT and the original framework.

- [ ] Explain remaining candidate work against the original triangles using comparable physical states; remove avoidable geometric false positives.
- [ ] Find and reproduce the contact/trajectory error, correct it within the existing geometry interface, and pass both W1/W8 full grasp.
- [ ] Preserve original triangle results and measure complete frames again.

Inspect primitive geometry, contact storage and two-state DAT contracts/math. Do not change controls, iteration budgets, friction law or the original solver schedule. Candidate counts alone do not establish correctness.


Confirmed geometry discrepancy: in a two-box face patch, translate the anchor
from1mm separation to41mm while all four existing episodes remain1.0. The
persistent geometry kernel emits zero rows (expected four geometrically valid
retained features). `polygon_contacts` applies the new-contact margin to all
clipped points before the existing episode rule can run.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| COACD-05 | P1 | Primitive patch geometry prematurely removes valid retained features outside the birth margin | check_primitive_patch_episode.py: W8 retains all4 valid features at41mm with episode1, retires at0.005 | Requested retained feature now bypasses birth-margin/selection gates; original episode owns retirement | done | y: continue fixing the reported bug |


#### Contact correction and controlled comparisons

Production correction is confined to `tile_shape_polygon.py` and
`tile_contact_geometry.py`: a retained requested feature is evaluated regardless
of the birth margin and four-point new-contact selection. New separated pairs
outside the margin skip clipping. No candidate scheduler, AL law, control,
iteration budget, friction or native triangle arithmetic changed.

The W8 two-box lifecycle regression passes (4 valid retained contacts per world,
then zero when episodes expire). Rebuilt the6 affected offline persistence and
response artifacts for sm_89; strict runs imported no compiler and spawned no
process. Convex W8 pair/reset/replay and native scenario results are recorded in
`results/franka-coacd/contact-fix/`.

The previous3787-versus2122 candidate comparison is trajectory-dependent. A
controlled static comparison loads the original mesh frame144 captured positions
and10 body poses into both representations, zeros proposals/curvature and forces
a fresh search. Results: mesh12VT+62EE=74, CoACD35VT+0EE=35. Neither contains cloth
self-contact candidates. This proves only this identical-pose static comparison;
it is not a swept-motion or full-frame speed result and does not close COACD-02.
The saved reproducer is `contact-fix/same_state_candidates.py` and report is
`same-state.json`; its input is `diagnosis/mesh-counts.geometry.pt`.

Full CoACD grasp still fails at both W1 andW8 after the contact correction: minimum
hold heights0.01770058m/0.01162257m, bilateral loads eventually zero. A W1 trace of
all420 frames shows height0.2314m atframe300,0.2256m at350 and0.1537m at360; both
finger loads are zero at360. A second run matches all420 reported samples exactly.
This is reproducible late slipping, not evidence of a nondeterministic execution
error. COACD-01 stays open; fixing COACD-05 did not fix the full grasp.

A diagnostic control triangulates the **same CoACD output** and feeds it into the
old native triangle collision path, retaining original mass, inertia, joint and
controller parameters. It also fails W1 full grasp (minimum hold height0.01153123m,
both loads zero). Its vertices/contact discretization differ from the original
528-triangle asset. This rules out attributing every failed grasp exclusively to
the primitive implementation; it does not prove CoACD approximation alone is the
cause, or exonerate primitive geometry. Saved reproducer: `coacd_as_mesh.py`;
report: `coacd-as-mesh.json`. No production mesh fallback was introduced.

Original triangle W1/W8 full420-frame regressions both pass. All121/968 hold
samples, including heights and loads, match the preceding tight-bounds baseline
exactly. Ruff passes the two production files and the lifecycle regression.
Complete-frame performance is not reaccepted while the required CoACD scenario
remains failing. Remaining diagnosis must distinguish geometry replacement and
contact discretization/history effects; do not retune controls to hide failure.


### 2026-10-11 compute/memory and persistence review

User asks whether remaining cost is computation or memory, and suspects contact
persistence/filtering in the dropped grasp. Scope here is evidence review;
no new production change is made.

- [x] Separate measured scheduling evidence from unmeasured memory bottlenecks.
- [x] Recheck the retained-feature gate and response representative replacement.
- [ ] Trace loaded finger contacts before loss through geometry, deduplication,
  retirement and rebirth, including key, normal force, episode and rejection reason.

The existing identical-input replay changed only physical geometry jobs4→128:
1.013758→0.239551ms, with identical sorted output. This establishes insufficient
parallelism in that captured workload; it does not distinguish arithmetic stalls
from unhidden memory latency. Register count255/thread, iterative GJK, clipping
and repeated pair evaluation per retained feature support investigating compute
and occupancy first. No DRAM bandwidth or local-memory spill counters were
collected; do not label the kernel conclusively compute-bound or memory-bound,
or extrapolate the old4413-pair replay speedup to the current complete frame.

The triangulated-CoACD control uses the same persistence/deduplication framework.
Its failure therefore does NOT rule out those shared mechanisms. The remaining
retained path requires the clipped feature key to equal the old key before the
episode lifetime check; when that feature is no longer returned, the retained
row can disappear even with episode1. This may reflect a legitimate geometric
feature transition or erroneous loss; trajectory evidence is required. Dedup
representative replacement also retires the old slot without transferring lambda,
as explicitly specified by the existing contract; its role must be measured,
not silently changed during geometry debugging.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| COACD-06 | P1 | Added feature identities can discard loaded contact history before the original episode rule | geometry-only/episode.json proves same pair/force survives face-to-edge change and margin exit, no duplicate birth; final W1/W8 grasp pass | Removed feature identities and geometry-owned lifetime; shared framework history rule remains | done | y: 收回 |


### 2026-10-11 authorized withdrawal to geometry-only primitive branch

User: “但是在我的规划里凸体计算只是原来的三角片计算的一个小分支而已”,
then explicitly “收回” after the proposed withdrawal of convex-specific feature,
filtering and lifetime logic. The authorization is to remove that added route,
not adjust controls, solver budgets, warmstart law, or parallel scheduling.

- [x] Delete convex patch clipping/feature-ID response route and its unused data.
- [x] Use one closest-point contact per primitive pair; integrate its distance,
  normal, weights and material points into original birth/persistence consumers.
- [x] Verify margin/episode and feature-transition continuity, original triangle
  regressions, convex face-contact regressions, full CoACD W1/W8 grasp and timing.

Update primitive-geometry contract before implementation. Keep geometric bounds,
necessary rigid-point Jacobians and whole-shape DAT handling. Record any lost
face-contact capability explicitly; do not hide failing regressions or restore a
second lifecycle path to make a scenario pass.


Initial withdrawal regression: both convex and box face-pair tests detect
horizontal drift (38/75micrometers). With a single distance witness, the existing
support's arbitrary tied corner creates an off-center force in the symmetric
parallel-face fixture. Correct the geometric tie only: average exactly tied hull
support vertices, use box-face center on exactly perpendicular axes. Restrict
this to GJK support; whole-shape motion bounds keep their existing support code.
The episode test's axis-aligned oracle must explicitly set an axis-aligned test
pose after initial slot birth; the first solve otherwise slightly rotates a box.
Do not loosen drift or distance tolerances.

Final withdrawal audit also found a shape-plane feature-token comparison that
cleared Active before the original plane refresh. Remove this additional history
reset and its unused feature tokens; plane sample geometry/availability continues
through the original plane active/normal rules. This is covered by the same user
authorization to withdraw geometry-owned identity/history decisions.


#### Verified withdrawal result

Removed `tile_shape_polygon.py`, `emit_primitive_response`, patch feature tokens,
selection gates and the shape-plane token-triggered history reset. Primitive
pairs now use fixed(kind=2,left,right) identities and the original shared birth,
persistence/episode, deduplication and publication code. Geometry supplies only
closest distance, normal, weights, local points and validity. Existing-pair lookup
precedes candidate geometry; no second persistent evaluation through candidate
clipping remains. Polyhedral equal-support ties use a centroid in GJK only, with
no epsilon tie enlargement. The whole-shape support bounds retain their existing
support policy. Native VT/EE arithmetic and all launch/solver budgets remain.

About400 lines are removed overall. Plane face tables now contain geometry only;
unused edge/face contact tokens and their encoding/32-corner limits are removed.
One-point convex-pair geometry replaces the former four-point patch; this is not
an assertion that one-point and multipoint friction/torque capacity are equivalent.
No second implementation or automatic fallback remains.

Final verification (`results/franka-coacd/geometry-only/final/`):

- Native triangle W1/W8 full420frames pass; all121/968 hold samples match the
  pre-withdrawal baseline exactly.
- CoACD W1/W8 full420frames pass. Minimum hold heights0.240303/0.238776m;
  minimum finger loads1.04316/1.39706N and1.45626/1.72894N respectively.
- W8 box/convex/capsule/cylinder plane tests pass, including30frames, reset and
  graph replay. W8 convex-pair and W1 box-pair tests pass with exactly zero drift
  and tilt after the support tie correction.
- W8 pair lifecycle test preserves identity and positive force when the closest
  feature moves face→edge beyond birth margin; zero duplicate births; expired
  contacts retire through the original episode threshold.
- Independent23-case geometry oracle,120 whole-shape DAT paths and160 swept-bound
  paths (51 samples each for the latter two) pass. Source/shape changes were only
  geometry and necessary bindings; no friction/control/iteration retuning.
- Final offline463-entry library built successfully. Strict production tests
  report zero compiler imports and subprocesses; explicit development geometry
  oracles are separate. Ruff and whitespace checks pass.

This resolves the tested grasp acceptance after the withdrawal. It does not
identify a unique causal share for each removed gate versus the support tie
correction. COACD-04 and overall fastest-path performance remain open.


Final full-graph Nsight timings at frame144,7 restored replays, ordinary PCG/RF:
CoACD W1 median14.6327ms; W8 whole-batch median24.5903ms. The same-turn native
control measured7.5853/15.5326ms. The earlier centered version before deleting the
plane reset measured14.5900/26.9954ms; both variants have identical reported grasp
samples, so do not infer a causal speedup from that W8 timing difference. Final
measurements, logs, hashes and validation are under `geometry-only/final/`.
The user's~6.5ms reference is the separately accepted BSR/burst replay path;
this ordinary-PCG convex result does not meet that target. No performance
acceptance or new scheduler adoption is claimed.


## 2026-10-11 register-pressure audit

User: “你计算一下寄存器压力”. Evidence collection only; no production or contract changes. Respect the user constraint that primitives share the original kernels and blocks. Inspect primitive-geometry.md and the existing geometry launch bindings.

- [x] Read current native and analytic geometry kernel register/local-memory attributes from the manifest-selected binaries.
- [x] Calculate resident blocks/warps on this GPU and distinguish theoretical capacity from the actual small grid.
- [x] Record the results and limits; keep COACD-04 open.

Evidence: `results/franka-coacd/register-pressure/{inspect.py,current.json,report.md}`. Read the embedded cubins selected by the current manifest using CUDA driver function attributes and occupancy API. All source/manifest hashes match geometry-only/final/validation.json; artifact hashes also verified. No production edits, compile, or GPU kernel execution.

Response geometry: 76→221 registers/thread (+190.79%), 64→240 local bytes/thread; at128 threads/block, theoretical residency6→2 blocks/SM, occupancy50→16.67%. Retained geometry(dedup=True):79→199 registers,64→240 local bytes, same occupancy reduction. DAT VT(32threads):178→250 registers,0→224 local bytes, occupancy remains16.67%; DAT EE156→157, zero local, occupancy remains25%. GPU has24SMs,65536registers/SM,1536threads/SM.

This quantifies current GJK-containing binaries, not a future SDF-only kernel. Local bytes do not identify spill traffic. The current W1 response grid contains only4blocks total: at most16/1152 device warps=1.389%, so the6→2 resident-block cap is not itself binding for this launch. Do not equate theoretical occupancy reduction with a3x runtime slowdown. COACD-04 and full-frame performance remain unresolved.

## 2026-10-11 direct-geometry register experiment

User: “那你试试吧 压缩寄存器 搭配fp16也许”. Use the mathematical-algorithm-development skill. This authorizes an isolated no-GJK implementation/measurement experiment; preserve production source and library until supported-domain integration is accepted. Read primitive-geometry.md, vocabulary.md, math/dual-state-dat.md and the current geometry/persistence/DAT bindings. Experimental contract: contracts/primitive-direct-experiment.md.

- [x] Implement direct geometry inside an isolated copy of the existing kernels; no added launch or blocks.
- [x] Measure FP32 register/local memory and matched workload timing against current binaries.
- [x] Try FP16 temporary storage; measure actual register effect and numerical error rather than assume savings.
- [x] Verify complete triangle coverage, scale/rotation, near-contact classification, and supported whole-pipeline cases; report unsupported combinations and unresolved production work.

### 2026-10-12 measured outcome and user steering

User steering: “注意大局”. Stop expanding compiler variants; prioritize original triangle path, simple direct geometry, correctness and whole-step timing. Experimental results are in `results/primitive-direct-experiment/report.md` and `summary.json`; production was not replaced.

Candidate geometry221→187registers and240→64local bytes after removing GJK. Direct retained199→168; DATVT250→220. The earlier80–128 estimate was too optimistic for the whole mixed kernel. Effective residency hints achieve128/96registers but local footprint grows256/384bytes; same720pair4block replay18.28µs becomes19.15/19.20µs. This does not justify forced register limits. FP16 temporary rotation matrix leaves187registers and fails140/366 precision cases (max41.6µm normalized distance error), so reject this precision variant. No classification failure was observed; do not claim proven missed contacts.

FP32 variants pass366geometry cases and12W1/W8sphere/capsule30frame+reset+replay runs. Native code fingerprints unchanged;256native VT outputs bitwise equal in triangle-only/current mixed/direct mixed kernels. Identical reset-inclusive replay15.46/15.75/15.75µs respectively, not evidence of a meaningful direct-mixed regression. No extra launch/blocks used.

Whole-step capsule/cloth fixture,35×35,9capsules,20×5RF,gravity: baseline35.560ms versus directFP32 7.472ms from the exact same saved starting allocations,7restoredreplays, both runtime health checks pass. Both start496contacts, end484/416: witnesses/active sets differ within the step. This is not an identical-contact arithmetic speedup, not Franka, not BSR, and not a long-grasp acceptance. Production sources/manifest hashes match the previous validation.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DIRECT-01 | P1 | Experimental direct domain is not yet a complete production replacement | Cylinder–triangle/general cylinder pairs and polyhedra deliberately return invalid; only supported combinations were tested | Before adoption, explicitly narrow the production API and complete required supported-domain scenario acceptance; no silent fallback | open | |

The requested experiment is complete; production integration/cleanup and COACD-04 remain unresolved. Do not install the restricted experimental library as a production fallback/default.

## 2026-10-12 full-step cost clarification

User: “你这跑了多少次 多少候选 为什么要7.5ms”. Diagnose only; preserve production and experimental kernels. Distinguish7 restored whole-step samples (20 outer ×5PCG/RF) from the separate720-pair single-geometry replay. Collect candidate visit counts for the exact frozen whole-step input and per-stage CUDA kernel durations; eager profiling kernel sums must not be mislabeled as the7.472ms graph time.

- [x] Count physical and DAT candidate visits over the complete frozen step.
- [x] Profile stage/kernel cost and explain what7.5ms includes with measured evidence.

Measured same frozen directFP32 step: W1,1225cloth vertices/2312triangles/9capsules.20physical refreshes visit20068VT+3626EE=23694queue rows; first5153rows, last975.21DAT rounds visit21043VT+3626EE=24669rows.20retained refreshes inspect8483previous-live rows. Final416contacts. Repeated visits are not unique pairs and not exact distance-call counts (existing-slot/geometry filters apply).

Separate Nsight eager attribution:1641GPU kernel executions; localPCG2.917854ms, DAT/search2.135870ms, fullcontactrefresh1.683391ms, body/dual/other0.742591ms; sum7.479706ms. Within these groups newgeometry0.226527ms, retainedgeometry0.248864ms, DATVTgeometry0.303072ms and DATEEgeometry0.053984ms, totaling0.832447ms. Thus7.472ms is the whole20×5step, not the direct-distance branch. Stage sums are from a separate diagnostic invocation and are not asserted to be an exact partition of the seven-replay graph median. Raw evidence:diagnose-count.json,direct-stages.nsys-rep/.sqlite/.attribution.json,full-cost-summary.json. Production and experimental kernels unchanged.

## 2026-10-12 BVH AABB load clarification

User: “bvh现在是加载一对aabb还是好几个？” Read-only check of the active retained_dat.tile_search_cache.group_query_program (the operation present in the preceding trace). Per traversal lane/iteration, one query AABB is reused against one loaded node AABB (6FP32 coordinates,24bytes), plus escape/leaf metadata (2int32,8bytes). Source expresses the coordinates as three vectorized2-float loads; this is not a claim about DRAM transaction count. Each VT query is split over up to8 subtree lanes, each EE query over2. Thus one query can test several nodes concurrently across lanes, while each lane visits a single node at a time; this is not an8-wide child-node load in one thread. Evidence:retained_dat/tile_search_cache.py:115,287–313. No algorithm/source change.

## 2026-10-12 reason for binary BVH versus BVH8

User: “为啥没用bvh8 有啥理由吗 寄存器不够？” Read-only search of current contracts/records/source and commit subjects found no BVH8 implementation, comparative benchmark, or register-limit rejection. The runtime-search contract explicitly preserves24B binary-node bounds and excludes packed-node conversion for the previously authorized scheduling optimization. That explains the current scope, not a demonstrated superiority of binary BVH. Current query kernels measure63registers/thread(VT),56(EE), distinct from187direct-distance registers; no evidence that register capacity prevented BVH8. Possible wide-tree implementation costs (layout/refit/traversal changes, traffic versus reduced dependent traversal) remain hypotheses until tested. Query stages together take0.768031ms in the diagnostic frame. No source/contract change or BVH8 adoption.

## 2026-10-12 Franka burst regression check

User: “测试franka burst版本的速度 是否被拖慢”. Benchmark only; preserve production sources and installed libraries. Use accepted Franka45×45 frame144 complete-frame replay, dt1/120,20×5RF, original native triangle geometry, W1/W8, CUDA events with state restoration outside timing. Reference burst-recovery.md and resident-burst-experiment.md; retain distinct BSR and indexed128 variants.

- [x] Repeat accepted benchmark with current production sources/artifacts.
- [x] Check replay correctness and compare same-variant historical timings; disclose measurement scope and noise.

Franka45×45 native triangle robot, dt1/120,20×5RF, complete frame144 replay including search/DAT/AL. CUDA events; reset excluded. Existing frozen operator/planning snapshot reused; each process reconstructs the current frame trajectory and records all frame calls. Production unchanged.

| run | samples/config | W1 BSR ms | W1 indexed ms | W8 BSR ms | W8 indexed ms |
|---|---:|---:|---:|---:|---:|
| first-production | 5 | 7.572 | 7.803 | 15.142 | 14.411 |
| production21 | 21 | 5.667 | 5.693 | 15.357 | 14.584 |
| direct21 | 21 | 5.793 | 6.005 | 15.507 | 14.445 |
| production21-repeat | 21 | 5.492 | 5.941 | 16.207 | 15.238 |

Historical recovery medians: W1 BSR6.424/indexed6.908; W8 BSR14.931/indexed14.280ms. More recent recorded W1 BSR7.536/indexed6.333ms. Do not compare different variants as if they were the same.

All four runs pass native tape equality, finite state, zero uncovered pairs, deterministic replay and BSR/indexed bitwise equality. Final W8 indexed state hashes match across three21-sample processes. Production and directFP32 use the same83 unique frame kernel binaries/inputs/arguments; only irrelevant build timing metadata differs. Solver/body-fusion libraries unchanged between these runs.

W1 slowdown is not stable: first7.572ms, repeats5.667/5.492ms. DirectFP325.793ms uses identical triangle-path binaries, so this experiment does not introduce a register penalty into this Franka native frame. W8 measurements are modestly higher than historical (BSR+1.4% to+8.5% across current production runs); cannot certify zero regression or assign cause from this historical comparison. Environmental cause has not been instrumented. No claim of full burst grasp trajectory or primitive Franka speed.

408 timed full-frame replays total across modes/world counts; additional warmup/correctness/trajectory steps excluded from that count. No production source or library edits; isolated harness changes only increase repetitions and record kernel provenance/final hashes. Reproduction: original check_burst.py --worlds1,8 with a separate output and reused frozen snapshot; subsequent21-sample runs use the copied reused/capture.py with the same BURST_* environment, replacing only the run_precompiled library argument for directFP32. Full logs and raw measurements retained alongside this report.

## 2026-10-12 Franka mixed direct primitive burst benchmark

User: “带上无gjk的primitive呢 会变慢吗”. Isolated benchmark under primitive-direct-experiment.md; no production adoption. Pending preference, assume original Franka triangles plus two supported capsules touching the cloth, same45×45/20×5/frame144/BSR timing. Analytic burst variants already exist; compile analytic reference assembly only for numerical checkpoint comparisons.

- [x] Exercise actual direct primitive contacts in the mixed frame.
- [x] Validate analytic BSR checkpoint and complete replay before reporting speed.
- [x] Compare native triangle control, disclose changed physical contacts and timing variability.

2026-10-12. Keep original528Franka mesh triangles and add two fixed capsules under cloth, on static panda_link0. Radius8mm, segment half-length25mm, axes along x, world centers(.43,±.10,-.0078)m. Same45×45cloth,20×5RF,dt1/120. Use isolated directFP32 AOT library and existing analytic BSR assembly/solver libraries. Production unchanged.

The144th complete frame is replayed21times per mode/world count, each restored before CUDA-event timing. Control is the original Franka scene measured immediately afterward with the same directFP32 library. Reset copies excluded; native search/DAT/AL included. Geometry is physically different, so this is not a same-contact arithmetic comparison. Both trajectories are constructed with ordinary PCG before the BSR frame replay; not a full burst grasp validation.

| whole-frame mode | original triangles ms | plus2capsules ms | increase |
|---|---:|---:|---:|
| 1/bsr | 5.689 | 10.797 | 89.8% |
| 1/indexed | 5.919 | 10.582 | 78.8% |
| 8/bsr | 15.579 | 29.022 | 86.3% |
| 8/indexed | 14.619 | 25.954 | 77.5% |

Actual mixed contacts:29–34primitive rows per outer iteration,610row visits over20outers. Total contact rows893–993 along this frame. No GJK geometry library is used. This small supported mixed case is significantly slower; previous pure-triangle timings cannot establish mixed-path performance. Added physical contacts, changed trajectory and mixed-kernel execution all contribute potentially; stage attribution is not yet measured, so do not assign all cost to registers or SDF.

Checks pass W1/W8: native tape exact; finite states; no uncovered pairs; deterministic replay; BSR/indexed outputs bitwise equal. Native-versus-BSR differences reported by the existing acceptance method (maxAllQ1.4757mm,BodyPose8.786e-6). BSR checkpoint matrix relative error8.088e-10,RHS exact,displacement relative1.832e-7 versus analytic CSR reference. Existing numerical thresholds retained. The fixed capsules do not test dynamic primitive torque on robot links.

Harness repairs only, all under this results directory: augment URDF bodies before model construction (post-construction mutation leaves proxy layout stale); remove occupancy check for unused legacy resident reference with103707B shared memory (its launch is never used); actual CSR/BSR partitions still validate resources. Compile reference reused/publish/direct with VERTEX_ANALYTIC_CONTACT=1; copied direct.cu also uses plane_fields and contact_point helpers instead of old4-field state/mesh-only lever. Before these reference corrections, checkpoint rejected RHS relative error0.23753; no failed-run timings were accepted. No validation threshold relaxed.

Reproduction: run build_reference.py offline, then run_precompiled.py with results/primitive-direct-experiment/fp32/full-library and this directory's capture_snapshot.py followed by reused/capture.py. Include this directory in PYTHONPATH; set BURST_MULTI=1,BURST_LIVE=1,BURST_DIRECT=1,BURST_DIRECT_LIB=direct_contact_rows_sparse.so,BURST_FRAME=1,BURST_SYM=1,BURST_STATE_FUSION=1,BURST_RECOVERY_WORLDS=8,BURST_RECOVERY_COUNTS=1,8 for replay. Existing analytic burst/assemble/indexed and body-fusion artifacts copied from installed burst/artifacts. Logs,fixture,snapshot,checkpoint,all raw21sample timings and control retained alongside this report.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MIXED-01 | P1 | Direct geometry does not preserve native burst speed when actual primitives coexist with triangles | results/franka-burst-mixed-20261012/report.md;W1BSR5.689→10.797ms,W8BSR15.579→29.022ms | Attribute same-state mixed frame cost before choosing kernel/register changes; distinguish additional contacts from mixed-path overhead | open | |

## 2026-10-12 MIXED-01 attribution

User: “查”. Diagnose mixed directFP32 burst slowdown, preserve production. Profile same accepted complete-frame replay, count candidate work, separate additional contacts/trajectory from mixed-kernel cost; retain prior numerical checks. Evidence under results/franka-mixed-diagnosis-20261012.

- [x] Attribute control/mixed complete-frame cost.
- [x] Identify dominant measured cause with matched-input checks where needed. Largest increment is contact assembly under much higher cloth-self workload; first inactive-shape divergence traced to PCG solve. Exact numerical failure remains open.

# Mixed primitive slowdown and video diagnosis

2026-10-12. User requests diagnosis, then video. No production source/library change. Isolated copies reuse the validated frame replay. Evidence includes three Nsight traces, workload counts, per-frame saved trajectories and rendered comparison video.

## Measured workload and stage cost

Same original45×45/20×5RF/frame144 configuration. Control retains original mesh; mixed adds two touching capsules; far keeps both capsules atx10.43,z1, with zero primitive contacts. All use the directFP32 experimental geometry library. Three restored eager BSR replays per Nsight profile; GPU kernel sums below are independent diagnostic timings, not an exact partition of the earlier CUDA-graph event medians.

| measure | control | touching capsules | distant capsules |
|---|---:|---:|---:|
| physical candidate row visits |2122|86542|5496|
| VT visits |326|14632| — |
| EE visits |1796|71910| — |
| previous-live rows per outer |36–41|893–999|46–73|
| GPU kernel sum ms |7.206|13.007|8.156|
| complete BSR assembly ms |1.308|3.468|1.337|
| burst solve ms |.658|.831|.648|

Largest individual assembly increment:contact_bsr_finish .280→2.392ms (+2.112ms). Contact ordering .045→.733ms; new geometry .113→.650ms; publication .141→.549ms; query1.597→1.969ms; DAT geometry .540→.852ms. Number of CUDA kernel executions stays1045/frame. Therefore neither a new launch count nor GJK iterations explains the bulk of this result. Matrices grow modestly10018→10629uniqueBSRblocks; active contact vertices at checkpoint28→252 and cloth–cloth rows0→904. At actual post-frame144 trajectory, control38contacts/0cloth-self, mixed993/922cloth-self/31primitive, far70/23cloth-self/0primitive.

The distant-primitive profile costs about.95ms more GPU kernel sum, mostly distributed mixed-path overhead and changed contacts. It is NOT a pure register overhead measurement because the trajectories have diverged. No claim that all remaining difference is memory or arithmetic. In particular guard_tiles .108→.308ms and DAT geometry .540→.682ms merit later same-state analysis after correctness stabilization.

## Visual and physical failure

Saved all301states (0–300), same current ordinaryPCG20×5trajectory used to prepare the burst benchmark. Video comparisons do NOT claim continuousBSR simulation. Fullframe144burst replay was the only substitution in prior benchmark. Rendered three simultaneous columns (control/touching/far), two fixed cameras (overview/fingerdetail), 2xslow playback, with total/cloth-self/primitive contact counts. File videos/comparison.mp4 verified with ffprobe:1440×920,151frames,30fps,5.033s. Inspected frame144 and300 with depth-correct rasterization.

Touching-capsule case fails grasp and one finger separates. This is not just image evidence: prismatic-joint transverse anchor residual is3.47mm at144,5.68mm at180,224.78mm at240,215.52mm at300; control is below1.4µm at those checkpoints. Thus earlier finite/repeatable/zero-coverage and CSR/BSR agreement checks were insufficient for physical scenario acceptance. Do not describe them as proving valid grasp or use the90% figure as intrinsic primitive arithmetic overhead.

## First divergence with inactive primitives

Control versus distant-capsule positions are bitwise identical through frame89. Frame90 first divergence is at outer4 PCG solve: correction differs3.638e-12m and residual7.45e-9; before that solve, cloth/body positions, live geometry, weights/state, RHS and inverse matrices are identical. Routing-key vertex indices differ by the expected4proxy IDs, not contact physics. After outer6 soft position differs1.63e-9m; subsequent iterations amplify it, ending the frame with2.30mm cloth difference. At144 the difference is14.96mm.

This localizes the inactive-shape divergence to sensitivity/amplification in the existing solve path, not an initial erroneous capsule contact or different triangle geometry. It does not yet identify the exact floating-point instruction, RF/PCG conditioning failure or prove a particular implementation bug. Touching case also changes physical support from frame1, so the two failures cannot be assumed identical without further evidence.

## Status

Initial diagnosis status (superseded by the verified correction below): performance attribution and requested video completed; mixed physical correctness failed. The failed artifacts remain available. Current acceptance and limitations are recorded under the final 2026-10-12 verification below.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MIXED-02 | P1 | Supported no-GJK mixed case failed grasp and finger joint constraint; inactive shapes changed native motion | Original failure: videos/comparison.mp4, joint-errors.json. Resolved reproducer: franka-correctness-20261012/verification.json, installed-inactive-w8.json and fold-verified-comparison.mp4;1260frame physical folds, bitwise inactive equivalence, W1/W8 ordinary420frame regressions | Restore native plane-point arithmetic and correct second-grasp geometry; retain explicit transport validation | done | 必须解决 |

## 2026-10-12 RF/dt and distant-shape contamination follow-up

User asks why contact cloth vibrates unlike prior videos and notes that distant capsules change the cloth substantially. Verified trajectory explicitly installs residual_forwarding=True,dt1/120,sweeps20,inner5; scalar storage is SI. Treat inactive-shape trajectory divergence as a regression to diagnose, not acceptable floating-point noise. Mixed physical failures remain open. Capturing kernel-by-kernel PCG outputs at frame90outer4 to localize the first difference. Historical videos have multiple grids/material variants; do not attribute differences to unspecified old video.

## 2026-10-12 user authorizes resolving all observed correctness failures

User: “即便是普通的franka cloth我也生成过demo视频 根本没有这样的震动”; “你必须把所有问题都给解决掉”. Continue the mathematical-algorithm-development workflow. This authorizes fixes, not relaxed acceptance or parameter retuning to hide failures.

- [x] Reproduce saved ordinary Franka cloth inputs and resolve excessive contact vibration relative to its historical demo.
- [x] Reproduce the saved full fold demonstration inputs; verify physical motion against saved evidence.
- [x] Resolve inactive distant capsule influence and verify its trajectory remains unaffected.
- [x] Resolve contacting capsule instability/joint failure; verify complete trajectory and contact invariants.
- [x] Recheck original triangle burst performance and mixed performance after correctness fixes.

Relevant contracts: franka-cloth-grasp.md, franka-cloth-fold.md, primitive-geometry.md, primitive-direct-experiment.md, local-pcg/residual-forwarding and rigid-body/contact math as localized. Preserve original triangle framework; no GJK or extra primitive solver stages. Old saved runs include failed variants: read metadata and raw trajectories, never select a convenient video as a passing baseline.

MIXED02 localization: frame90outer4 first differing operation is cached body action, finger8 translation y; ordinary plane point direction uses translation + cross product, analytic mode expanded a 3x6 Jacobian sum for all mesh plane points too. Restore native cross-product expression at the analytic surface witness (no force/tangent or schedule change). Full-trajectory inactive-shape verification pending.

### Authoritative 20x5 reference recovered

Read historical task transcript containing the saved fold demo. At2026-10-06T10:33:44Z user explicitly said “没时间磨叽了 就先跑那个旧法向新切向。我要看到franka这个把衣服叠起来”; at12:43:54Z “20x5这种设置就是我们想要的 没法再改了”. The two-fold run uses this isolated normal approximation, fold-cloth material,41x41,20x5RF,dt1/120. Recent plain45 benchmark uses production PSD-normal approximation and flexible material (50x lower bending rigidity). Do not cite the unrelated10x10 demo as the user's baseline. All further acceptance remains20x5. Recovered source variant is isolated per franka-cloth-fold.md, not silently adopted as a global constitutive change.

Inactive fix: point-motion-library W1 full420frames is bitwise identical to native for soft positions and body poses; no primitive contact. No native body-action binary changed. Contacting300frame rerun no longer has detached finger joints; full420frame checks running.

### 2026-10-12 grip failure re-opened; historical reproduction verified

User: “不对 脱手了 绝对有问题 必须解决”. The earlier inference of completed folds from joint residual/hull area is withdrawn. `fold-restored.mp4` is failed evidence: its current replay loses the second patch before the scheduled opening. Replanning from current cloth (`fold-live-plan`) also fails: at frame840 finger normal loads in a traced equivalent run are0 and0.039N; by860 both are0, although opening is scheduled at1080. The old accepted run has bilateral1.539/1.665N at840 and continues transporting the patch.

Recovered original code with original fresh model construction and search capacity reproduces **all1261 q/pose states and1260 controls bitwise** against `results/franka-double-fold/run1`: evidence `results/franka-correctness-20261012/fold-old-verified`. The20x5 old-normal/new-tangent baseline is reproducible and holds both folds. Current isolated old-normal AOT run differs first at frame1outer3 solve, after identical assembly and identical first two solves. Capturing the first differing operation; do not attribute this to absentRF,dt, insufficient iteration budget, or claim the second-fold planner alone fixes it.

Diagnostic provenance correction: `fold-old-trace` and `fold-old-fresh` are INVALID as old-source comparisons: their wrapper imported the fixture before importing vertex_lab, allowing the fixture's src insertion to select current production. They are preserved as failed harness evidence. `trace_fold.py` now imports vertex_lab first and prints its actual path. `fold-old-verified` selects the saved source and has the exact trajectory comparison above. `fold-current-trace` selects isolated current-source old-normal plus fold-library and reproduces fold-live-plan exactly.

Isolated RF seed reduction experiment: restore adjacent per-thread accumulation corresponding to the legacy power-of-two padded reduction, keeping one existing128-thread kernel and FP32. `fold-rf-library` reproduces the entire first87frames bitwise; originalAOT first diverged at frame1outer3. Full fold still fails. First remaining divergence is frame88, where cloth/finger contact starts; next capture compares contact/DAT and cached action. No production RF patch adopted yet.

Restoring the cached action's original multiplication order by caching only relative direction reproduces frame88 exactly; next divergence at frame89 is in DAT anchor (max0.682µm before assembly), consistent with later authorized conservative publication margins. Both rounding experiments still fail second grasp, so they are not adopted as a cure and are not evidence that the mathematically equivalent reductions themselves were incorrect.

Actual missed-grasp geometry: at840 in fold-current-trace the second patch's hand-local z spans121.22–126.97mm; in fold-relative-trace121.24–128.38mm. Both fingers end at120.74mm. The entire selected patch is beyond the fingertips after closure, and normal loads fall to0. Saved successful baseline has patch103.02–121.68mm, mean113.46mm, spanning the pads. Existing planner copies the first ground-grasp offset (`t0 - rest[first].mean`), placing elevated, deformed material at the fingertip rather than the pads; closure can expel it downward because ground no longer supports that patch. User authorized all failure fixes; isolate a geometry-only second-grasp correction using the inward flat finger-pad centers, preserve physics/budget and original first-fold references. Verify the actual complete run before adoption.

Pad-midpoint control run completes both folds without premature release: maximum hand-relative patch drifts7.20mm/7.10mm vs failed second grasp476.76mm. Its first600frames remain bitwise identical to the pre-planner-fix run. Far capsules also reproduce all1260frames/control values bitwise with zero primitive rows. Actual capsule contact case retains sound joints (peak0.0150mm) but this first planner correction still slips at1031–1034 before opening1080. Keep `fold-mixed-final` as a failed intermediate despite its directory name. Contact rows/loads decline as the cloth leaves the fingertip; initial second patch has6.86mm axial height range below its mean. Refine geometric insertion using the full patch extent, capped by existing finger-plane radius clearance; no friction, material, controller gains or budgets changed. Required mixed acceptance remains open until rerun/visual check.

Added independent saved-trajectory transport check `tests/robot/check_fold_transport.py`: each material patch must remain within its own rest diameter of its initial hand-relative position until scheduled opening. Old accepted reference and corrected control pass; known failed control and intermediate mixed run fail. This is a no-early-release gate, not certification of strain, alignment or solver convergence. Native and primitive explicit J^T K J checks pass with the installed point-motion artifacts, compiler imports/subprocesses forbidden. Ruff and whitespace checks pass.

The RF/cache-order experiment with depth correction still loses the control patch at frames982–1000 (134.33mm drift); the corresponding contacting case passes. This is not a stable correction and remains isolated; do not promote either numerical experiment. Current full-depth planner places some material above the flat pads (hand-local95mm versus pad upper edge102.24mm), while the patch lower part is near113mm. Center the deformed patch bounds inside the actual pad bounds instead of placing its distal extreme at their midpoint; retain the existing ground-clearance constraint and verify both control and contact cases. No solver or physical parameter change.

### 2026-10-12 final drop correction and verification

The adopted correction has two parts only: restore native translation-plus-cross-product evaluation for mesh plane witnesses in the analytic body action; and center the deformed second-grasp patch bounds on the actual finger-pad midpoint, clipped by existing plane clearance. No RF/cache-order experiment was promoted. No new kernel, buffer, block schedule, FP16 arithmetic, contact persistence rule, friction/damping/material coefficient, or numerical budget was introduced. The full-depth intermediate is superseded because it can push material past the upper pad end. The planner uses collision-mesh/joint geometry, not tuned insertion offsets.

All final fold cases use the recovered41×41 old-normal/new-tangent material source,20×5RF,dt1/120. This remains the authorized isolated fold demonstration, not a global switch from production's PSD normal. The direct-FP32 capsule library also remains the existing isolated supported-domain experiment. Installed production artifacts receive only the body-plane arithmetic correction; original native body-action binaries are unchanged.

Evidence: `results/franka-correctness-20261012/verification.json`, final directories `fold-control-centered`, `fold-mixed-centered`, `fold-far-centered`, and `fold-old-verified`. All1260frames complete. Both material grasp patches remain with the hand through their planned openings at420/1080. Second-grasp maximum relative drifts: original11.52mm, correctedmesh7.69mm, contactingcapsules13.32mm; all below the unchanged26.16mm patch-diameter guard. Both finger forces never simultaneously vanish during either closed transport interval. Contacting case actually exercises up to51primitive rows. Maximum joint anchor residual is0.0165mm native and0.1713mm contacting, versus the previous detached-finger error224.8mm.

Far capsules produce **bitwise identical soft positions, body poses and controls for every frame** to corrected native, with zero primitive contact. First600frames of corrected control/contacting cases are bitwise unchanged from the corresponding pre-planner runs. Thus the example change is confined to its second grasp. W1/W8 ordinary420frame inactive and contacting reports, plus installed native/primitive independent JᵀKJ checks, are retained in this directory. The1260frame far rerun explicitly forbids compiler imports and subprocesses and passes.

Render `fold-verified-comparison.mp4`:316frames,30fps,1680×906,10.533s, physical time, synchronized full-arm/detail views of original / corrected mesh / actual contacting capsules. Reviewed840,960,1040,1080,1260: both lifts and final released folds are visible. Capsule meshes are rendered from their actual rigid transforms; only their0.2mm top protrudes through the plane. This verifies transport/release, not exact corner alignment. Raw peak stretches remain1.530 /1.682 /1.653. Full-cloth acceleration p99 is11.65 /11.71 /11.80m/s²; individual maxima are83.82 /99.53 /154.83m/s². Trajectories need not equal the historical source, and these raw transient differences are disclosed rather than called zero vibration.

Matched existing burst benchmark, complete frame144 replay,45×45 standard production material,21samples: W1BSR native6.0969ms, contacting7.8838ms; W8BSR batch16.4925ms/21.0422ms. All repeated-state/coverage checks pass. This supports no regression against the user's approximately6.5ms native reference, but **does not claim** identical mixed cost or continuous1260frame burst physics. The fold video uses the ordinary coupled PCG path with its historical material approximation; do not conflate the two scopes.

Reproduction of the final far fold (the trace wrapper reinstates archived allocation sizes and records actual library/source provenance):
```
FRESH=1 CAP_PLACEMENT=far PYTHONPATH=results/franka-correctness-20261012/plain-fold-source .venv/bin/python tests/performance/run_precompiled.py results/franka-correctness-20261012/fold-library results/franka-correctness-20261012/trace_fold.py results/franka-correctness-20261012/plain-fold-source <new-output-directory>
.venv/bin/python tests/robot/check_fold_transport.py <new-output-directory>
```
Omit CAP_PLACEMENT for control; set it to mixed for contacting capsules. The current production example supplies the verified centered-grasp references. Preserve all earlier failed runs, including directories misleadingly named final; only the centered runs above carry this acceptance.

Final installed-library regression: `installed-inactive-w8.json`,420frames×8worlds, all native/far states bitwise equal, max joint residual0.01729mm; compiler imports=0/subprocesses=0. Scoped Ruff formatting/lint and git diff --check pass. The completed checklist refers to these recovered baseline/reproduced failure cases; it does not adopt the isolated primitive domain globally, certify exact fold alignment, or assert zero motion/transient differences from the historical source.

### 2026-10-12 membrane-normal history audit

User asks whether vibration was caused by the normal term and when it changed. Audit only; no solver/contract change authorized or made. Git show/log -S/blame identify f2d379895620c7421931f6f52371f2976e71a0f5, author2026-10-05 16:56:25+08:00, commit16:56:41+08:00, “Fix membrane tangent and revise dual-robot cloth grasp setup”. This introduced membrane_tangent_coefficients and the PSD energy-Hessian normal block in tile_math.py77–108; purpose was removing artificial normal stiffness at stress-free rest. This is material normal curvature, not collision-normal direction. The later37cfa31 adds prepared coefficient consumption but leaves those formulas unchanged.

On2026-10-06 18:33:44+08:00 the user requested the isolated old-normal/new-tangent fold demo; main production was not reverted. The archived successful video and current corrected fold comparison use that isolated variant. Earlier primitive/ordinary benchmark video used main production PSD normal and a different material/grid. Therefore these videos alone do NOT establish normal-only vibration causality: bending stiffness differs50x, damping and resolution also differ, and an inactive-shape arithmetic regression was independently found. The prior user-facing completion message omitted this source-variant distinction; clarify it explicitly. A matched one-variable normal-only trajectory comparison is still required for causal attribution; existing restored-demo acceptance does not supply it.

### 2026-10-12 user adopts old-normal/new-tangent in production

User: “1.直接把旧法向+新切向写入生产路径。删掉之前的错误法向。2.视觉还是不对 地面摩擦是多少？” Explicitly adopt the old normal approximation in the sole production membrane tangent, retain corrected tangent-plane action, and remove the superseded normal spectral formula. Follow mathematical-algorithm-development: update contract/math first, then all consumers, offline artifacts, independent oracle and scenarios. This is a material tangent approximation change, not a force/energy/friction change.

- [x] Replace the production normal block, including native/prepared and burst consumers; remove superseded executable formula.
- [x] Rebuild affected offline artifacts and verify independent normal/tangent/force identities and W1/W8 paths.
- [x] Make the fold example consume production source directly; verify against the approved old-normal reference.
- [x] Read actual saved ground friction: old run1, corrected control and mixed models all have plane_friction0.7, mesh friction1.6, plane_damping0; no friction change requested or made.

The user still rejects the visual result; restore the visual-quality item to open pending a concrete discrepancy diagnosis. Successful transport alone does not close it.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| VISUAL-03 | P1 | User-reported bulging behind one finger remains unlocalized; previous vertex82 diagnosis addressed the inter-finger region instead; contacting-capsule second grasp also fails | Divergence summary/video establish0.662→7.740mm from one seed change. `results/clamp-amplification-20261012/summary.json` identifies negative material/bending/inertia curvature and7.5–9.4% local perturbation amplification through native solve/DAT, in both reference and pulse states. Friction/damping follow-up above finds unchanged old/current material, no sampled force/AL projection mismatch, and persistent bulging after damping increases; frictionless suppression is not valid grasp evidence. Earlier mixed failure preserved | Validate a robust remedy against the identified compressed-cloth instability and perturbations as well as the old trajectory; precision/order restoration alone is insufficient evidence | open | y: 必须把所有问题都给解决掉；查；找 |

VISUAL-03 clarification: user says “接触是指头周围明显震动”. Focus diagnostics on hand-relative grasp vertices, not whole-cloth acceleration. Existing final runs have second-grasp relative second-difference RMS/max: original0.259/3.518mm; correctedmesh0.251/5.735mm; contactingcaps0.481/9.012mm. The contacting spike is frame1031 at vertex120, and correctedmesh peak is frame1027 at vertex79. This confirms localized transients remain even though transport passes; capture contact geometry/history around these events.

Production-normal validation: `results/production-old-normal-20261012/aot-changes.json` records64changed/463entries:1prepared material,59compact material and4resident material; all other installed AOT entries unchanged. Burst native/analytic/reference consumers rebuilt. The independent membrane oracle passes214cases, including64exact rotated collinear and12rotated rest states (normal curvature maxabs5.604e-6). Installed precompiled-library W1/W8 plane/joint/contact/material oracles pass with0compiler imports/subprocesses. Full production-default1260frame fold is **bitwise identical in q,pose,controls** to fold-control-centered, establishing production adoption rather than a private material variant. Production Franka45 W8 completes420frames with every hold sample retaining height and bilateral load. Fresh burst frame144 W1/W8 native/BSR/indexed checks pass, uncovered pairs0 and repeatability exact; five-sample BSR medianW1=6.266ms,W8batch=13.080ms. These do not close VISUAL-03.

VISUAL-03 no-capsule localization: `control-jitter.json` captures720refresh/finish samples at frames1018–1035 after a matched replay checkpoint. At1028outer0, loaded triangle row(0,79,3723) persists with essentially unchanged normal, transported multiplier intact at refresh, then unloads after the first solve. No preceding loss of this contact key or normal flip is visible. Joint target increments become abrupt at the same event: max component0.0708rad at1027,0.1446at1028,0.20199at1029,0.20483at1030. Second-transport maximum joint target second difference is0.16445rad control,0.31402mixed,versus0.09665old. The existing unconstrained seven-angle/six-pose IK permits large redundant arm motions; this is evidence about controller references, not proof of a contact persistence defect.

Isolated geometric reference experiment (`probe_ik.py`, not adopted): hold the redundant base target at frame600 and solve the remaining six angles for the **same saved Cartesian targets/orientation/timing**. Control exact pose residual<4.2e-12. Full physical replay keeps first600frames exact; second-patch relative second-difference RMS/max0.0993/1.4246mm versus0.2505/5.7349mm before and0.2593/3.5175mm old. Patch maximum hand-relative drift18.85mm; do not hide this versus previous7.69mm. Mixed fixed-base IK becomes unreachable during post-release withdrawal at1148; preserve failure and do not adopt as a universal IK rule. Next experiment keeps the base reference during the grasp/transport/release phase, then restores seven-coordinate IK for withdrawal, initialized continuously from the preceding solution. No physical joint is pinned, and no solver/material/friction/damping/time-budget change is involved. A separate smooth-base endpoint interpolation experiment chooses a different folded arm branch and is rejected; it is not a production fallback.

The complete phase-based reference experiment passes both cases: contactingcaps second-grasp local second-difference RMS/max0.1019/1.9555mm (prior0.481/9.012mm), mean-patch drift5.275mm, and minimum summed finger normal load3.096N. Control mean-patch drift5.656mm; the18.85mm number above is the maximum of individual vertex drifts, not patch-center drift. All first600states remain exact. Update the fold contract before applying the minimal reference-only fix in the example; the user's standing request to resolve all observed failures authorizes this correction. Production reruns and visual review remain required. No claim that every earlier transient came from IK or that contact-normal history was the cause.

VISUAL-03 user correction: “旧视频是没有异常拱起的”. The target discrepancy is abnormal cloth bulging near the fingers, not merely a temporal spike. Withdraw the just-applied base-target constraint and its production contract paragraph: it reduced the second-lift temporal metric but did not establish or fix the source of bulging (first600frames were explicitly unchanged). `fold-continuous*` and `grip-comparison.mp4` remain diagnostic experiments, **not** accepted production outcomes. Production example again uses its original seven-angle IK. Production old-normal/new-tangent adoption remains as explicitly requested. Continue old/current contact and deformation comparison during first grasp, without planner/material/damping/iteration changes.

User confirms first closure is the affected phase. Native/current frame140 vertex82 height8.816mm versus archived0.301mm; byframe144 it is9.983mm versus0.662mm. First-fold references are identical. New experiments follow `contracts/franka-clamp-diagnostic.md`; build only14native DAT preparation/geometry variants in a private library, testing the historical gap arithmetic. Git history identifies publication-margin introduction in f574d1b (2026-10-07), before primitive work. The prior RF/cache-only experiments also bulge at this vertex, so they alone are not a correction.

Historical arithmetic isolation results: restoring all three changes reproduces every soft position of the old run through frame243 (including closure/preload and early lift). A full1260frame run completes, but first diverges at244 and must not be described as fully bitwise equal. Removing only the DAT publication subtraction with current RF/cache arithmetic does NOT remove bulging (frame140 vertex82=7.371mm). RF/cache restoration with the production subtraction also bulges (8.889mm). Keep these causal limits explicit: neither one change alone is sufficient for this first-grasp regression.

Publication safeguard check: the repository's older `check_dat_publication.py` runner references a removed `make_pairs` API and cannot run unchanged. A diagnostic runner calls today's pairs_program directly and checks the same strictly-positive repeated-approach invariant. It does not silently treat an obsolete test's import failure as a pass. A separate conditional-margin diagnostic keeps the existing8e-7 margin only when the original gamma residual clearance does not already provide it; no production change. This tests whether unnecessary subtraction at well-separated contacts can be removed while preserving the purpose of the guard. Neither changing a margin nor improving the video alone authorizes weakening geometric safety.

Conditional-margin complete1260frame run matches the historical-arithmetic trajectory and therefore the archived baseline through243; both folds pass no-early-release. The repeated-approach oracle retains0.80094micrometre clearance and status0. Production adoption follows the standing user request to solve the regression while preserving the original triangle path: restore adjacent RF seed order and per-consumer original contact-action arithmetic; skip only redundant publication subtraction when the original gamma reserve already covers the same allowance. Preserve the exact two-pass DAT map, failure conditions and bound otherwise. Update component contracts first; no mathematical recurrence/force/material changes. Remove the compensating second-grasp pad planner and retain original reference generation. Required production W1/W8, primitive isolation, operator checks and performance remain pending.

Modernized the existing DAT test runner to call the current program factories, without adding production adapters. `relative-dat.log` passes W1/W8 common/opposing/third-party motion, monotone feasible passes, fused/unfused equality, permutation equality and8192FP64 upper-bound comparisons; `dat-publication.log` passes the original32-step positive-clearance regression. New `check_fold_transport --reference` tests closure/preload shape against the user's archived reference: isolated corrected run error0; known faulty production run is correctly rejected at15.619mm maximum coordinate error. The production example diff is now only optional --source defaulting to src; all previous planner compensation has been removed.

Actual production AOT rebuilt463entries in292.8s. `final-control` is bitwise identical to the isolated conditional-margin result for all1261q/pose and1260controls; first clamp matches archived baseline through243. W1/W8 Franka45 every-hold-frame checks and both independent native/primitive JᵀKJ checks pass. `final-far` has bitwise identical soft positions, body poses and controls across all1260frames; no remote-shape pollution remains in this regression.

Scope correction after full mixed rerun: removing the pad-fit planner was safe for this native restored run but NOT for the actually contacting-capsule run. `final-mixed` misses its second grasp (474.56mm patch drift); its first-fold cloth is physically changed by the contacting obstacles, leaving the second patch beyond the fingertip under the reused ground-grasp offset. Preserve that failed run. Re-test the previously verified geometry-only pad fit on both corrected-solver scenes; it does not affect first600frames and must not be called the cure for the first-clamp solver regression. Original seven-angle IK remains unchanged.

`check_rf_convergence.py` initially failed identically with the old and rebuilt libraries: the test supplied an inverse but omitted the prepared inertia matrix now read by the action. Populate its independently specified packed mass/rotational block as well, without changing production. The corrected harness passes parallel/independent/zero-RHS cases with5actions and maxerror1.863e-9. Seed-reduction FP64 oracle separately passes W1/W8 and1–2049partial blocks. Preserve the original failed logs as test-harness evidence.

Latest production evidence: `final-control-check.json` passes first-clamp reference with maximum coordinate error0 and both unchanged transport guards (maximum patch-center drifts4.390/7.139mm). Direct saved-array comparison finds the first q/pose difference from the old reference at244. The far case has four extra rendering vertices; compare only the1681 cloth vertices, which are bitwise equal for all1261states, as are all body poses and controls. `verification-final.json` records these scopes explicitly.

The precompiled-library oracle now expects the reused temporary channels to carry Jp; independent full JᵀKJ checks retain the operator acceptance. `final-library-check-v2.log` passes. Fresh complete-frame144 burst replay passes coverage and repeatability; five-sample median BSR W1=5.22854ms and W8batch=12.35046ms (`final-burst/recovery.json`). These are single-frame replay timings, not a continuous burst fold. The actual production video `final-grip-comparison.mp4` shows old / faulty / corrected at physical time with full-arm and finger detail. Reviewed180 confirms identical native first-clamp shape;1040 shows held second fold;1260 shows release. Later native cloth shape is not claimed identical to the old trajectory.

Rejected mixed-scene planner experiments: `final-centered-mixed` loses the second patch with145.04mm drift; `final-continuous-mixed` still loses it with136.95mm drift despite constraining the redundant IK reference through transport. Their native controls pass, but neither experiment is adopted. In the continuous mixed trace, bilateral normal loads decrease from about1.97/1.92N at970 to0.68/0.67N at980 and zero at985, before the planned opening1080. This establishes premature loss, not its root cause; no contact-history diagnosis or complete mixed fix is claimed. Production retains original planner and all physical parameters. VISUAL-03 remains open for the unresolved contacting case; the native first243frames reproduce the old reference, but the user-identified rear-of-finger symptom was not correctly localized by the subsequent vertex82 diagnosis; do not treat this as completed visual acceptance.

## C/D factor revalidation plan (2026-10-12; completed below)

The user confirmed C/D (outside the gripper ends) on `results/franka-factor-recheck-20261012/regions.png`. A/B and vertex82 are not the requested defect. Recompute all previous diagnostic outputs against the confirmed location, supplement missing current-arithmetic precision/RF/dt/material controls, and report grasp separately. This audit does not authorize changing production. D is partly outside the cloth at first closure; sample counts must accompany conclusions. Checklist: [ ] region-based prior evidence [ ] reduction/cache/DAT [ ] FP64 current arithmetic [ ] RF/dt [ ] material normal/stiffness/damping [ ] friction/history [ ] complete-view videos [ ] scoped conclusion table.

## C/D factor revalidation completed (2026-10-12)

用户在区域图中确认C/D：夹爪两端外侧。下表取第一次夹紧frame88–180，C区固定材料点288/289/290/329/330/331的最大离地高度；另用对应手指坐标系的移动空间框复查，除零摩擦因布滑移更换样点外，两种观测的峰值一致。旧视频基准0.648mm；D框此阶段无布（所有实验moving-region count=0），不能将其标为“测得高度为0”。高度是对该时段的度量，不等于脱手后的全程最大高度；曲率代理和抖动、占用计数、逐点差值另存JSON。

新跑18组FP32（每组4s，普通480步，dt减半960步），以及当前算术FP64（2s/240步）；复测已有一次seed扰动、旧算术FP64、阻尼/摩擦和胶囊轨迹。所有新FP32除dt与RF显式变量外保留20×5/RF/原控制，零摩擦不是有效抓取修复。Private JIT对照与AOT对照完整480步逐位一致，也与未改生产fresh-production逐位一致。它们与旧参考整块布在frame0–243相同；frame244后并非全程一致。142个生产Python文件哈希未变，未修改生产算式或参数。

| 单独因素或明确组合 | C最大高度mm | 首次运输中心漂移mm | 抓取中心门限 |
| --- | ---: | ---: | --- |
| 当前生产基准 | 0.648 | 4.390 | 通过 |
| 私有JIT对照 | 0.648 | 4.390 | 通过 |
| 只把RF seed全程改成交错求和 | 15.456 | 5.362 | 通过 |
| 只在第1帧outer2扰动一次seed | 0.806 | 12.632 | 通过 |
| 只缓存K(Jp)而非Jp（生产者/消费者同时切换） | 0.665 | 8.015 | 通过 |
| 只恢复无条件DAT publication allowance | 11.311 | 13.438 | 通过 |
| 只替换历史PSD材料法向刚度块 | 1.428 | 9.573 | 通过 |
| 只关闭RF，仍20×5 | 12.983 | 6.593 | 通过 |
| dt减半，同物理时间，插值控制 | 0.548 | 5.102 | 通过 |
| 当前算术FP64诊断 | 0.668 | 未覆盖完整运输 | 不判定 |
| 此前失败算术FP64（重测已有轨迹） | 14.635 | 未覆盖完整运输 | 不判定 |
| 膜刚度减半，阻尼时间不变 | 0.619 | 4.821 | 通过 |
| 弯曲刚度减半，阻尼时间不变 | 1.905 | 4.719 | 通过 |
| 只将膜阻尼时间改为0.001s | 0.643 | 13.799 | 通过 |
| 只将弯曲阻尼时间改为0.01s | 0.637 | 7.410 | 通过 |
| 同时将两种阻尼时间改为0.001/0.01s | 8.424 | 12.487 | 通过 |
| 两种材料阻尼全关 | 11.439 | 2.460 | 通过 |
| mesh摩擦1.6→0.8（含自接触） | 0.673 | 4.998 | 通过 |
| mesh摩擦全关（含自接触） | 0.967 | 487.002 | 失败 |
| 地面摩擦0.7→0 | 0.671 | 10.735 | 通过 |
| 每物理步首次刷新后清mesh切向乘子；保留法向和刚度 | 13.343 | 12.678 | 通过 |
| 远置胶囊（已有完整轨迹重新测C） | 0.648 | 4.390 | 通过 |
| 实际接触胶囊（已有完整轨迹重新测C） | 9.115 | 12.525 | 通过 |

结论修订：
- **持续改变RF seed求和顺序确实能在正确C区重现厘米级拱起**（15.456mm，frame167首次超基准3mm）；一次扰动不能替代该测试（峰值仅0.806mm）。这证明本例在固定求解预算下的轨迹对算术路径敏感，不证明相邻顺序在所有输入上误差更小或更稳。
- DAT、RF、材料阻尼以及切向接触历史干预也会改变该区形状。此前“DAT无关”“阻尼无关”“历史已排除”的全局结论撤回。清除历史使拱起更严重，不是已定位到历史代码错误，也不是建议的修复。
- 当前FP64接近旧基准（0.668mm），而失败算术FP64仍14.635mm，不能把问题归为单纯FP32不足，更不能把FP64当通用修复。FP64诊断物理动态指针全部double（生成代码记录无float指针），但为存储需宽整数、BVH包围盒采用已有per-leaf替代32-bit warp聚合，有少量静态阈值float；这不是执行细节完全相同的精度单变量证明。
- 单独材料法向块1.428mm、膜刚度减半0.619mm、弯曲刚度减半1.905mm，均未重现该实验中的厘米级拱起；不能据此宣称材料或接触几何法线全局正确。法向块始终指材料切线刚度，不是接触几何法线。
- 减半mesh摩擦和去地面摩擦未重现厘米级拱起；零mesh摩擦第一抓取失败（中心漂移487mm）。清mesh切向乘子480次确实生效，涉及832370行，最大清除切向乘子范数3.4194（原存储单位）；法向、刚度和地面历史保留，标记contact_response_ready=False后重新算响应，避免用旧缓存伪造结果。
- 材料/阻尼/摩擦相同并不能校准真实布料，也不能排除模型和非线性收敛问题。尚未取得C区完整非线性接触的收敛/唯一性证明；不能把多因素敏感性宣布为“现实合理的屈曲”。
- 首次运输门限仅验证抓取小片中心，不是全部单点/视觉验收。显著拱起的很多组仍通过，故不可用此门限宣布视觉修复。接触胶囊原有第二折失败仍保持open；本次不重测性能、不修改生产。

证据：`results/franka-factor-recheck-20261012/{replay.py,prepare_variants.py,measure.py,augment_metrics.py,measurements.json,verification.json}`；各case/model.npz及run.json保存实际参数，源变体有逐文件manifest；FP64保存独立源码/模板/生成CUDA。`factor-comparison.mp4`为6组同相机、无高度放大、无隐藏几何的C侧对比，simulation0–4s/241视频帧/30fps/半速，包含夹紧、抬起、释放。`outer-ends.mp4`另有C/D两侧、原基准/当前/失败算术/当前FP64的0–2s对比。人工检查frame180确认拱起位于C侧，未再用82号点作为目标。

Checklist: [x] correct-region prior evidence [x] reduction/cache/DAT [x] current FP64 [x] RF/dt [x] material normal/stiffness/damping [x] friction/history interventions [x] complete first-grasp video [x] scoped conclusions. AUDIT-01位置与复测完成；AUDIT-05后续全程一致性、AUDIT-09/11/12的唯一归因/物理标定、AUDIT-15接触胶囊第二抓、AUDIT-18全部修复声明仍未关闭。本次“验证完成”只表示这套因素对照完成，不表示解决了所有场景的稳定性问题。

## One shifted grasp (2026-10-12)

User: “你就夹一次 换个地方夹试试看会不会出现类似的”. Checklist: [x] move grasp along the same cloth edge via initial cloth translation -0.111m Y [x] one closure/lift/release at unchanged20×5RF,dt1/120/material/contact/robot controls [x] inspect C/D outer regions and actual transport [x] deliver full video and scoped result. Reuse the isolated clamp diagnostic contract and original fold/units definitions; no production changes. Output: `results/franka-shifted-grasp-20261012`.

Shifted-grasp result: completed exactly one new480-step/4s run, translating only initial cloth Y by-0.111m (12 grid spacings), with original first480 joint references bitwise identical. All material/mass/topology/rest-metric arrays unchanged;142 production source hashes unchanged. Both outer sides now have cloth. In closure frames88–180, fixed reference patches C/D peak at0.781/1.280mm. Body-following reference boxes peak0.691/1.279mm. To avoid missing deformation just outside the boxes, checked actual lower15mm fingertip outer Y extent, extending40mm outward and expanding X by15mm left/35mm into cloth:30–35 C samples,28–35 D samples; peaks1.227/1.279mm. Thus this single shifted production run does not reproduce the previous10–15mm outer-end bulge; nearby inward cloth folds remain visible, and this is not a blanket absence of wrinkles or a general stability proof.

Actual grasp patch peak mean height199.640mm; first transport mean drift10.791mm, worst individual17.981mm, patch diameter33.351mm. Fingers open to50.000mm body-center distance atframe480 and rendered cloth is visibly released; one closure only. Full comparison movie `results/franka-shifted-grasp-20261012/comparison.mp4` has241frames/30fps/8.033s at half speed, covering simulation0–4s; overview plus C/D closeups, with saved original run at left and the one new run at right. Reviewedframes144,180,480. Summary/inputs/source hashes in the same directory. Checklist completed: [x] changed location [x] one grasp at unchanged solver/material/control [x] C/D and transport inspected [x] complete video delivered. Existing broader stability and contacting-capsule tickets remain open.

## Right finger FEM velocity after summation-order change (2026-10-12)

User hypothesis: during stretching, an undamped velocity component may become internal loading and trigger the outer bulge; asks directly for velocity changes of the FEM patch beside the right finger near C. Do not substitute a convergence-budget study. Checklist: [ ] identify right-finger9 contact-adjacent FEM patch with a spatial map [ ] compare adjacent/interleaved RF seed order at identical physical inputs [ ] trace physical velocities and contact-relative tangential motion before visible C lift [ ] inspect matching friction response/history at the same physical and outer steps [ ] report timing, direction, and whether evidence supports the hypothesis without claiming unmeasured causality. Output `results/franka-right-finger-velocity-20261012`; current production vs seed-order factor case, not the one-seed pulse and not vertex82.

Right-finger velocity result (same request): traced `control` and `seed-order` through180steps without changing any state or budget; both q/pose trajectories remain bitwise identical to the factor-recheck originals. Stored soft velocities match physical accepted-position finite differences within3.36e-8m/s. This is actual physical-step velocity, not PCG correction or an outer-iteration speed. Selected finger9-adjacent material patch x[.195,.260],y[-.160,-.105] excludes the previously mistaken vertex82. Contact point166 and outer FEM triangle480=[246,247,288] are located explicitly in `results/franka-right-finger-velocity-20261012/velocity-chain.png`.

Observed timeline (adjacent/current vs interleaved seed):
- Frame140 (1.1667s), right-finger9 COM vY=-.026815 vs-.202952m/s; contacting cloth166 vY≈-.0271 vs-.2037m/s. Outer triangle480 mean vY=-.017941 vs-.154449m/s; its mean vZ=.001800 vs-.001455m/s. The large difference is initially in-plane, before the C bulge.
- At the same final-outer assembly, altered-run right-contact relative tangent speed on rows touching166 is at most.002198m/s, not.2m/s. Cloth is largely carried with the closing finger. Normal directions are mainly vertical (cloth under finger), and tangential forces are nonzero: cloth166 right tangential forceY=-1.9607N, ground tangential forceY=+1.9023N. Some rows are at the friction cone, others inside it; this does not prove exact stick/slip complementarity.
- Frame152 (1.2667s), altered finger vY≈-.000304m/s while outer triangle480 still moves at-.017883m/s. Representative outside node247 has no loaded finger contact and zero sampled plane normal/tangential response at each reported final assembly138,140,144,148,152,156,160 in both runs. This supports lack of direct contact damping there, but it is not evidence of a missing friction force: force eligibility/normal load determine Coulomb response, and the same absence occurs in the nonbulging control.
- The altered outer triangle is first stretched (max principal stretch1.07563 at148), then develops stronger compression: at160 its principal stretches are[1.016668,.954566], min principal nominal elastic membrane stress=-8.97015N/m versus control-.281516N/m. Elastic membrane force summed over triangles at node247 has Z=+.023610N versus control-.000325N. These are independent FP64 evaluations at accepted geometry, not a complete force/impulse budget (exclude bending, damping, inertia and contact).
- Frame161 (1.3417s), triangle480 mean vZ jumps to+.269255m/s versus+.003481m/s in control. C-side vertex288 subsequently rises to6.073mm at168 and14.266mm at180. The adjacent-sum control stays near.5mm at that vertex. Compression in the control later reaches roughly-4N/m without this same excursion; sign of stress alone is insufficient to establish a unique trigger.

The measurements support the user's proposed temporal mechanism of strong in-plane motion, remaining motion after the finger slows, local compression and then rapid out-of-plane motion. They do NOT yet establish a thermodynamic phase transition, a missing-friction implementation bug, the exact instability threshold, or independence from solver accuracy. The conspicuous pre-bulge change includes the actual finger-closing motion and timing despite identical references; one must distinguish this coupled finger/cloth trajectory bifurcation from high relative sliding at the finger surface. Do not replace this concrete evidence with a generic convergence claim or declare the systematic risk resolved.

Evidence: `trace.py` saves per-outer init/finish contact identities, weights, state, trial positions and plane state in each run/frame-*.npz; `contact_analysis.py` reconstructs force and relative tangent motion from the sampled state (maximum component error vs native response5.312e-5N); `material_velocity.py` independently evaluates the unchanged membrane elastic law and verifies selected nodal forces against energy central differences (max6.58e-11N); `plot.py` generates the map/timeline. JSON/NPZ outputs retain physical velocities and forces. Checklist: [x] locate C-side right-finger patch [x] matched sum-order traces [x] physical velocities before C lift [x] matching contact response/history [x] scoped timeline and hypothesis assessment. Root-cause/remedy and general numerical-reliability tickets remain open. No production source, material, friction or budget changes.

## Triangle compression and DAT audit (2026-10-12)

User: “我怀疑是面片异常压缩导致的 可能跟dat有关系 查”. Checklist: [ ] compare right-finger C-side triangle480 and adjacent triangles before/after actual DAT acceptance [ ] trace per-vertex fractions and binding plane/mesh constraints in control and seed-order runs [ ] distinguish compression already present in solver proposals from compression introduced by nonuniform acceptance [ ] independently check acceptance arithmetic and recorded constraint inequalities [ ] verify replay remains bitwise unchanged and report causal limits. Read `contracts/franka-clamp-diagnostic.md`, `contracts/dual-state-dat-acceptance.md`, `math/dual-state-dat.md`; preserve production and the existing20×5RF/physical parameters. Diagnostic output `results/franka-dat-compression-20261012`. Root-cause and remedy tickets remain open.

DAT/compression result: two read-only180step replays match corresponding control/seed-order q/pose bitwise; production source hashes unchanged.2279 acceptance samples per mode: full21 transitions/frame80–180 plus prediction/finalouter for1–79. Triangle480 fractions and plane caps are1 in every sample; atframe160 its seed-order principal minimum stretch0.954566 and area ratio0.970477 are already present in trial, accepted coordinates identical. Control minimum stretch0.992061. Therefore direct clipping of this outer triangle is excluded in the fully traced window, not every indirect DAT/history effect.

A real differential-acceptance compression mechanism is measured closer to finger9: seed-orderframe142 prediction triangle320=[164,165,206], fractions[1,.659856,1], min stretch.979077→.944545, vertex165 loses.505731mm Y movement. Binding mesh VT[1972,165,166,206] gives the observed fraction; all three plane caps1. DAT scales whole displacement, including tangent, for a geometric separation constraint. Atouter0 min stretch returns.978989 with fullacceptance; frameend.973132 equals trial. Frame141 triangle245 similarly.984374→.956351 under DAT then.984113 at frameend. Nonbulging control also has this mechanism at90/outer1: triangle323.996449→.971837 because groundcap166=.120619; frameend.992859. Transient clipping compression is therefore not a unique or sufficient explanation of the later C bulge. Independent trial is unchanged; accepted anchor feeds contact refresh, so earlier indirect effects remain an open hypothesis.

Verification: all accepted soft coordinates match FP64 evaluation of the FP32 operands r+a*d rounded once to FP32, bitwise; all trial snapshots unchanged; statuses0. Soft plane caps independently reconstruct exactly. Two-pass FP64 recurrence on recorded coefficients differs by at most2.2912e-7 from directed-rounding native. Checked46922control and56738seed-order recorded inequalities; minimum slack1.616e-12/4.168e-12m, none negative. These are recorded constraints, not an independent candidate-completeness proof. First plane-cap diagnostic incorrectly read the initially zero construction-time table; fixed to capture live per-stage table and reran both traces; no production edits. Selected64-triangle patch physical88–180 minimum area ratios.950608/.932999, minimum directional stretch.920673/.922004; no area collapse in that measured patch, and substantial compression exists in the nonbulging control too. No strain limiter, DAT bypass, solver/material/friction retuning or root-cause fix adopted.

Evidence: `results/franka-dat-compression-20261012/{report.md,trace.py,analyze.py,constraint_audit.py,triangle-stages.json,acceptance-verification.json,constraint-audit.json}` plus raw stage NPZs and per-mode verification/source hashes. Checklist: [x] actual trial/anchor deformation [x] per-vertex fractions and binding constraints [x] direct versus preexisting compression [x] arithmetic and recorded inequalities [x] bitwise unchanged replay and causal limits. AUDIT-19 remainsopen for the indirect causal mechanism and remedy; this completes requested observation/audit only.

## Matched nonbulging compression comparison (2026-10-12)

User: “没对比无拱起压缩么？” Checklist: [x] report matched triangle480 control/seed-order compression at the same frame [x] compare pre-excursion peak compression rather than different triangles or times. Re-read independently evaluated `results/franka-right-finger-velocity-20261012/material.npz`, unchanged accepted geometry. Atframe160: control directional compression0.793945%, min nominal elastic stress-0.281516N/m; seed-order4.543366%,-8.970150N/m. Atframes88–160, maximum directional compression is1.691970% at155 versus4.543366% at160; largest compressive stress magnitude0.928653N/m at153 versus8.970150N/m at160. The control later reaches2.391388% and-4.695866N/m at175 without the corresponding centimeter-scale bulge. Directional compression is1-min singular stretch, not area loss. These matched data were present but omitted from the previous concise answer. Both trajectories exhibit compression, but the target triangle's compression/load before the seed-order excursion is materially stronger; do not use the existence of compression in both as an exclusion. This does not establish a universal threshold or DAT causality; existing tickets remainopen. No production or diagnostic algorithm changes.

## Artificial compression intervention (2026-10-12)

User: “人工注入压缩试试”. Checklist: [ ] inject a documented local in-plane preload into the nonbulging control [ ] retain zero-injection and signed reverse/stretch controls plus measured compression amplitudes [ ] preserve all Z coordinates, stored velocities, material, solver, contact and robot inputs at injection [ ] track subsequent C-side height/vertical velocity, strain and grasp through one complete grasp [ ] verify original trajectory before intervention and unchanged production [ ] report whether imposed compression alone reproduces the symptom, without inferring original DAT causality. Scope follows the new isolated intervention section in `contracts/franka-clamp-diagnostic.md`; inspect `math/membrane-tangent.md`, `math/dual-state-dat.md` and existing independent material evaluator. Output `results/franka-compression-injection-20261012`.

Artificial compression result: ran5×480steps with current production (control, target2.4%, target4.543366%, target7%, equal-magnitude opposite-sign extension). Injection afterframe160 is position-only XY, preserving every Z coordinate and stored velocity; full affine core9mm, smooth taper to23mm around triangle480,16changed softvertices. Actual minimum stretches meet requested targets within7.3e-7. At4.543%, largest displacement.729756mm, membrane energy increase.357731mJ; actual minimum elastic nominal stress-9.968352N/m, exceeding original failed frame160 magnitude8.970150N/m. The imposed full strain tensor, curvature and loading history are not the original failed state's, so this is a localized preload sufficiency experiment, not a matched-state substitution.

C-region fixed six material vertices160–180 maximum heightsmm: control.527472;2.4%.651177;4.543%.677030;7%.767402;reverse stretch.565045. Original seed-order reference over exactly the same window15.455674mm. No centimeter-scale C bulge reproduced. The nextphysicalstep161 releases target4.543%→.307700%, compressive stress9.968→.051245N/m;7%→.607649%,stress15.171→.670696N/m. There is no sustained imposed compression or extra velocity, and the one-time displacement is explicitly excluded from physical finite-difference velocity interpretation. This result rejects a simple local instantaneous-compression threshold explanation for this intervention, but does not exclude compression as part of the original coupled dynamic mechanism, continuous forcing, velocity field or earlier DAT influence.

All5cases complete onegrasp/lift/release with no simulation failure. Existing grasp-center transport guard passes; maximumcenterdriftmm4.390(control),4.413(2.4),4.460(4.543),4.108(7),3.725(reverse). No-injection q/pose all481states bitwise match originalcontrol; allintervention runs match throughpreinjection160. Z, storedvelocity andrigidpositions unchanged at injection; originalphysical controls/material/contact/RF budget preserved; productionPython hashes unchanged. Movie`results/franka-compression-injection-20261012/comparison.mp4` has241frames30fps8.033s, halfspeed covering0–4s, fourcolumns control/4.543/7/originalseed-order, overview+Ccloseup, noheightscale/geometryomission. Reviewed180correctCoutsidebulge reference and480release. See`report.md`,rawtrajectories,injectionarrays,metadata,measurementsandverification. Checklist:[x] documentedlocalpreload [x] controlsandamplitudes [x] unchangedZ/velocity/production [x] responseandfullgrasp [x] trajectory/sourcechecks [x] scopedconclusion. Existingroot-causeandDATcausalitytickets remainopen; nofixclaimed.

## Bulging-state transplant (2026-10-12)

User: “从拱起组抽帧放入无拱起测试”. Checklist: [ ] extract measured pre-excursion state from seed-order donor, primarilyframe160 [ ] continue with current nonbulging arithmetic using cloth geometry only, cloth geometry/velocity, coherent whole physical state and complete donor runtime state [ ] preserve failures from geometrically inconsistent partial transfers [ ] verify donor/prefix provenance and unchanged production [ ] compare C-region subsequent growth and complete first grasp [ ] report what is sufficient without attributing cause beyond the intervention. Reuse diagnostic contract with explicit state-transfer experiment; no production algorithm change. Output `results/franka-state-transplant-20261012`.

State-transplant results (same request): six valid480step newruns: donor,full-160,full-156,cloth-q,cloth-qv,physical. Currentcontrol reused the bitwise-verified prior480step run underunchangedproduction. Allvalidnewruns match their specified donor/control q/pose prefix bitwise. Donor whole481states also matches savedseed-order bitwise. Complete-state experiment preserves exact donor simulation instance, replacing boundRFseed kernel with currentadjacent kernel after156/160; count6480/6400subsequentcalls provescurrentkernel actuallyexecutes. Initialdiagnostic factory-flag-onlyswitch did not replace boundkernel; rejected under`results/franka-state-transplant-20261012/rejected-dispatch-only`, thenfixedandrereun. No reportedmeasurement usesrejectedcase.

Cfixedpatch highestheightmm fromtransferthrough180: current.527472;cloth-q1607.640016;cloth-qv1607.028515;fullphysical16014.985077;completestate16015.599722;completestate15615.465643;unswitcheddonor15.455674. InitialCheight.885461mm at160/.531125mm at156, so notsimplycopyingavisible15mmbulge. Maximumsamevertexnewrisemm6.754555/6.526716/14.460756/15.075401/14.947038 forfiveinterventions. Fullphysical transfers clothq/v,rigidcommittedpose/velocity/rdot,jointcoordinatevalueswhilepreservingrecipientcontact/plane/searchhistories. Subsequenttriangle480meanvZpeakphysical=.289673m/s;full160=.269765;full156=.316850. Allcompletegraspcenterguardspass;centerdriftmm4.338(clothq),4.216(clothqv),4.879(physical),8.401(full160),5.539(full156). NoDATinitialseparationfailure. EveryproductionPythonhashunchanged; partialcopyarrays independentlycomparedtodonor; q-only velocitiesunchanged.

This establishes state-dependent continuation: byframe156 the actual donorstate canproduce the Cbulge undercurrentarithmetic, evenwhileCheightis.531mm andtriangle480compressiononly1.1905%. Fullphysical donorstate cancontinuewithrecipientcontacthistory andnearlyreproducethe15mmbulge, so importingdonorcontacthistoryisnotnecessaryforthislatecontinuation. It doesnotexcludethat history,friction,DATorothercoupledforces helpedcreatethestate earlier. Geometry-onlyandclothqvhybrids changegeometryrelativetorecipientfingers/history; donotclaimisolatedphysicalcausalityorcollapseallstateinformationintoonecompressionpercentage. Previouslocalartificialpreloadnegative result doesnotexcludeactualcompressioninstability. Noalgorithmfixadopted.

Evidence`results/franka-state-transplant-20261012/report.md`,measurements,percaserawstatesandverification. Movie4columnscontrol/clothq/physical/full156,241frames30fps8.033s,0–4sathalfspeed;checked168/180Coutsideandfull480coverage. Checklist:[x] donorstate [x] partial/coherent/fullcurrentcontinuation [x] retaininvalidharnessresult [x] bitwiseprefix/copy/kernel/sourceverification [x] Cnewgrowth/fullgrasp [x] scopedconclusions. Root-cause/remedyandAUDIT-19remainopen.

## Features of the pre-bulge frame (2026-10-12)

User redirects: “重点不在谁制造了这个 而是这个帧的特征是什么”. Checklist:[ ] characterize actual donorframe156/160 versus nonbulging control and failed-to-trigger artificial compression [ ] compare full local deformation/stress direction and spatial support, curvature, velocities/strain rates and elastic-force directions [ ] report directly measured discriminating features rather than upstream provenance or a single compression scalar [ ] preserve causal limits and production. Use existing accepted states, independent membrane elastic law and existing correct C-patch geometry; no production or trajectory intervention. Output`results/franka-state-features-20261012`.

Pre-bulge frame features completed: independently evaluated accepted frame156/158/159/160/161 control/donor and160/161 artificial4.543/7 preload, at correctCpatch andtriangle480. The strongest measured distinction at160 is broader contiguous compressive stress plus existing curvature and a very different elastic-force direction. Atsharededge247–288, dihedralangledeg control.176215,artificial4.543 .177555,donor2.420627. Triangle480surface tilts.215613/.230078/5.737527deg. Connected-to480 patch withminstress<-3N/m:0/9/23triangles,0/385.031/983.969mm²restarea; thresholds1/5N/m also stored, notclaimedphysicalcriteria. 247neighbor-relativeheight.026140/.026140/.622034mm. DonorcompressiondirectionnearY, whilecontrolnearX; donorprincipalstress(+1.211,-8.970) versusartificial(-3.526,-9.968), so equalminimumstretchdoesnotmeanmatchingfullstrainorload.

Independent membrane+bending elasticforce at247, control/artificial/donor: inplane magnitudesapproximately.389/36.115/.546mN; signedZ-.814885/+.220599/+17.575784mN. DonormembraneZ+23.609776mN exceedsbendingrestoringZ-6.033992mN; artificial+.742914-.522315mN. This iselasticforceonly, notnetacceleration. Donor246/247highpoints haveelasticZ+5.405/+17.576mN while288neighbor-relativevalley has-2.667mN; describesamplificationofexistingundulation, notuniformupliftofwholepatch. Artificiallargeinplaneelasticforceandtinyverticalforceareconsistentwithitsrapidinplanepreloadrelease. DirectlymeasuredZvelocity247-.257/-.257/+68.121mm/s.

Earlier156 alreadydistinguishesstates: minprincipalstretchratecontrol+.315780/s versusdonor-1.572630/s, opposingelongation/compression; edge247–288dihedral.001280/.438999deg;247neighbor-relativeheight.004442/.079294mm;Zvelocity.258742/8.570245mm/s. ThisdoesnotrequirealreadyvisiblecentimeterCbulge. At160 artificialanddonorinstantaneousminstretchratesareactuallysimilar(-.431525/-.421311persecond), so thatscalaraloneisinsufficient. Noassertionofcausalnecessityofeachfeatureorfullconstrainedstability/real-materialvalidity.

Evidence`results/franka-state-features-20261012/report.md`,features.json/npz,bending.jsonandcomparison.png. FP64force-energyFDmax6.04e-11N;stretch-rateFDmax1.59e-9/s; bending247ZFDmax4.30e-12N. Savedstatesonly, noproductionortrajectorymutation. Checklist:[x] correctframe/controls [x] stressdirection/support [x] geometry/velocity/elasticforces [x] explicitfeaturesandscope. Rootcauseremedyticketsremainopen, butthisrequestisaboutdescribingthestate, notupstreamgeneration.

## Upward elastic-force jump frame transplant (2026-10-12)

User: “找这个向上弹力突变的那帧 放入基准跑”. Checklist:[ ] locate the measured upward membrane+bending elastic-force rise at the same C-side node247 using every physical frame [ ] distinguish continuous rapid growth from an actual discrete jump and report selection rule [ ] extract the selected frame and preceding frame into the current baseline, reusing exactly matched existing transfers where available [ ] verify transfer/prefix/source and compare subsequent new C growth [ ] show the targeted comparison. Preserve original inputs and20×5RF; no production changes. Reuse diagnostic contracts for statefeatures/transplant. Output`results/franka-force-jump-20261012`.

Upward-force task completed: scanned every accepted frame88–180 at correct247 with independent FP64 membrane+bending law. Largest upward increment in both89–160 and89–180 is159→160:8.975818→17.575784mN (+8.599966mN); preceding156/157/158 values.170592/1.673638/4.432388mN show continuous sampled growth, not evidence of a mathematical discontinuity. Elastic force excludes other terms. Initial isolated scanner autograd inplace-normalization error fixed before accepted measurements.

New159 donor extraction plus physical/geometry-only transfers complete; matching160 transfers reused after productionhash equality. C initial/maxthrough180mm: physical159 .680663/14.437761, physical160 .885461/14.985077, geometry159 .680663/6.734316, geometry160 .885461/7.640016; baseline .509480/.527472. Maximumsamevertexnewrise13.925926/14.460756/6.053652/6.754555mm. Physical159 force247 at160 drops to7.579532mN then rises to16.904237 at161; largevz .408765m/s at162. Thus exact160 force peak is not necessary as transplant starting point:159 state develops bulging under baseline with approximatelyoneframe delay. Does not prove physical correctness or any individual feature necessary.

Bothnewrecipientruns480steps, bitwiseprefix, exactcopiedstate and geometryonlyvelocity/bodypreservation, unchangedproductionhashes, nofailure; graspcenter guards pass. Force247z159 centralFD error3.91476e-11N. Evidence results/franka-force-jump-20261012/report.md, rawstates, force-series/selection/continuation-force/measurements/verification/reuse-verification. Movie241frames30fps8.033s coveringcomplete0–480grasp, baseline/physical159/physical160/donor; reviewed180correctCoutsideandforceplot. Checklist:[x] frame-by-frameforce [x] explicitselection/rapidgrowthdistinction [x] selectedandprecedingtransplants [x] provenance/source/newgrowth [x] targetedcomparison. Underlyingrootcause/remedyticketsremainopen; nofixclaimed.

## Cause of the159→160 elastic-force rise (2026-10-12)

User: “查这个突变的原因”. Checklist:[ ] decompose the measured247 elasticFz increase into membrane/bending and incident triangles [ ] separate geometry/slope and strain/stress effects with exact algebra and saved-state probes [ ] locate change across prediction/trial/accepted outer updates and inspect direct DAT/contact relevance [ ] verify independent derivatives, saved-trace provenance and unchanged production [ ] state demonstrated mechanism and unresolved upstream/full-system claims. Read diagnostic contract, membrane tangent and DAT math. Read-only saved-state diagnostics; new isolated probes only, no production change. Output results/franka-force-rise-cause-20261012.

Force-rise cause result: exact polar split of159→160 membrane increment11.414350mN isorientation10.001096 (87.62%) plusstretch/stress1.413253; bendingincrement−2.814384 giveselasticnet8.599966mN. Fourincidenttriangles401/403/480/482allcontribute. 160prediction reducesFz8.975818→4.399666, then20outerupdatesincreaseit17.575784; noisolatedoneiterationjump. All9verticesin247elasticforcesupporthaveDATfactor1throughall21transitions andacceptedforceequalstrial. Direct247mesh/groundforceszeroall160outers;159earlygroundcontactretainedinraworacle, so donotgeneralizetoearliercontacthistory.

Small signed247Zprobe159: membrane dFz/dz+17.305895,bending−13.697996,total+3.607898N/m. Including existingmetric/benddampingandinertia givesHzz−3.468193N/m versuscontrol+22.063709. At160singlepointHzzbecomespositive2.533317; do notclaimpersistentnegativediagonal.9pointverticalmaterial+damping+inertiaminH160−12.231684excludescontactsandisnotfullconstrainedstabilityproof. ProductionRHS160outer19Z+16.615678mN,lastcorrection+.105028mm; finalacceptedindependentfull247Zresidual+17.439961mN withmeshincidentemptyandgroundnormalzero. Thuslocalcompression/geometryfeedbackandunfinishednonlinearconvergencecoexist. Positiveapproximatetangentdoesnotmaketrueenergyconvex; noalgorithmremedytested.

Evidence report/decomposition/stages/local-feedback/residual-oracle andforce-rise-cause.png underresults/franka-force-rise-cause-20261012. Newread-only161stepcontrolandseed-orderreplaysbitwiseq/pose,unchangedsource; oldDATtracehashescurrentand158–161endpointsbitwise. IndependentRHS80stagesmax2.75048e−7N; curvatureFD3stepsizes,minstepmax2.12e−9N/m. Checklist:[x] membrane/bending/elementdecomposition [x] geometry/stressandmicroperturbation [x] prediction/outer/DAT/contactlocation [x] derivatives/provenance/source [x] directmechanismandcausallimits. AUDIT-20openforconvergence/physical-validityremedy; earliercompressioncauseandAUDIT-19remainopen.

## Historical loading and loss of restoring response (2026-10-12)

User: “你这查到的太浅了 我需要的是历史成因 相变成因”. Checklist:[ ] trace loading/velocity/contact history before159–160 against nonbulging baseline [ ] locate earliest relevant loss of restoring response and distinguish constrained/dynamic instability from bare elastic Hessian [ ] identify the boundary/force/motion change that builds compression and changes stability [ ] test selected pre/post-transition state history by isolated continuation or controlled intervention [ ] verify provenance and numerical diagnostics [ ] report causal chain, demonstrated interventions and unresolved limits, not repeat terminal force decomposition. Keep same correctCregion and controls. Reuse numerical diagnostic contract; no production changes. Output results/franka-bulge-history-20261012.

Historical/transition diagnosis evidence: actual right-finger loading diverges well before160. Donor right-pad cloth/ground loaded-contact subset fully slides at137 versuscontrol140. Groundfrictioncapacity136→140 donor21.499→12.452N vscontrol23.133→20.045N; fingertipnormalZ30.711→17.738N vs33.056→28.480N. Body9 hasnodirectfloorforce; loadtransmittedthroughcloth. FingerYtravel128→160−15.259mm vs−8.545mm; donorstopsabout151/control158. Donor151Vy166/247/288≈−2.98/−22.94/−39.98mm/s, soouterclothcontinuesapproachingstoppedfingerregion.

CorrectC9pointverticalH includesfullmaterial,existingdampingandinertia; freezeallmeshincident/groundloadednodes. Donor128–155freecurvature≥0,156first−.093406N/m,157−4.473084;control128–160nonegative. Fixed156directionat155/156: membrane+.627832/−3.305764, bend2.999018/3.063843,inertia.147160both,damping.001393/.001356,total+3.775403/−.093406N/m. Modeallupwardonnodes205/246/247/248/288; freeatboth155/156. XY156+Z155 gives−.168084,XY155+Z156 gives+3.847558: inplaneloadingcrossesthresholdwithoutimportinglargerz. Notcompleteequilibriumbifurcationproof.

11new480stepcontinuations: fullcurrentseedbound-switch128/132/136/148/151/155 and151zeroY/zeroZ/zeroXY/zeroXYZ,155zeroY. Cpeakthrough180mm12.069/15.088/14.777/15.981/15.837/15.779;151zeroY6.576,zeroZ15.649,zeroXY.711611,zeroXYZ.641323;155zeroY5.423. All151initialC.506853mm; positions/rigid/historypreservedexceptspecifiedclothvelocity. ZeroXYpreventsstrong480compression(minstress151–160−.252546N/m versusfull151−7.899433),retainspositivefixedmode155–160; zeroZdoesnot. Rightfingerpose152–160zeroXYmaxdifference.021500mm fromfull151. RemovedkineticenergyXY114.672µJ vsZ.265µJ; notsameenergyorlocal-onlyprobe. Thiscausallysupportscontinuedinplanemotion→compression→lossrestoringresponse→bulge. Doesnotproveindividualvelocity/physicalinertiauniquecause. Earlyswitch128still12mmmeans137notfirstnumericaldivergenceoruniqueRFtrigger.

Frozen151/155additional20→500outerupdateswithnofurtherphysicaltime flattenCto≈.5mm,480minstress−.181/−.326N/m, butglobalsoftmaxresidual.027327/.146325N: NOTconvergedreferenceorfixedproduction. Restoredallaliasedstoragesandcontinuedto161bitwiseexact. New2loadingreplays160framesbitwise;11continuationprefixes/copy/currentkernelcalls/sourcehashverified; curvatureFD155/1568.21e−9/8.49e−9N/m. All11oldgrasptransportguardspass5.27–12.91mmmaxcenterdrift. Movie241frames30fps8.033s,full480graspbaseline/full151/zeroZ/zeroXY;reviewed180correctC/480release. Read-onlyharness4vs8plane-stateparseandsource-spliterrorsfixedbeforeacceptedresults. No productionchanges.

Evidence results/franka-bulge-history-20261012/report.md,history/transition/comparison/loading/frozen/verification/grasp-guardandrawtrajectories. Checklist:[x] loading/motion/contacthistory [x] constrainedfree-directiontransition [x] measuredloadingsequence [x] matchedvelocityinterventions [x] provenance/derivatives [x] historicalchainandscope. Underlyingrootcausepartiallyopen: earliestnormal-load/contact-historysplitnotindependentlyattributed; physicalversusunderconvergedvelocitycontributionunquantified; noverifiedremedy. KeepAUDIT-19/20andcontactvalidityticketsopen. Do notpromotethisdiagnosisto“全部问题解决”or“真实材料必然如此”.

## Scale / preconditioning diagnosis (2026-10-12)

User: “你查一下 如果是极小误差累计导致的 那么必须进行缩放了”; clarification: scene/units and solver scaling may both be tried, with priority making mN cloth forces matter through preconditioning. Checklist: [ ] inspect existing block preconditioner, residual scales and stopping mask [ ] locate first numerical divergence and growth [ ] compare unchanged frozen systems with isolated scaling/precision/iteration probes using raw soft/body residuals [ ] distinguish unit relabeling, metric changes, finite precision and nonlinear underconvergence [ ] record limitations and leave unverified remedy open. Relevant contracts: local-only-pcg, local-pcg-residual-forwarding, franka-clamp-diagnostic; math: units, residual-forwarding-experiment, membrane-tangent. No production change in this diagnosis.

Scaling diagnosis completed for requested probes; remedy remains open. Five identical frozen donor initialized systems (frame1outer2 and128/136/151/160outer19), seven configurations each: original5/20/100 RF actions;softM weights16/256/1/16 at5; seedglobal-onlyFP64 at5. Recomputed truef−Ax withunchangedproductionaction, restoredallaliasedstorageandcontinuedto161bitwise. Firstseedsamepartsdual-kernelprobe locatesfirstdifferenceframe1outer2:alpha1ULP=1.490116119e−8, current/olderrorsrelativeFP64partsum+8.745166e−9/−6.155995e−9. Acceptedfirstframeqmaxdifference7.214µm; numericalperturbationamplificationconfirmed, notproofofmonotonicsmall-erroraccumulationoruniquerootcause.

At128/136/151/160outer19softshareofinitialrMr67.59/95.27/99.30/91.50%; all5actionshadowrho/floorratiosbillions, budgetendsbeforenumericalmask. Existing3×3soft/6×6bodyJacobi already normalizesblockresponse; clothnotgloballyignoredbyrigidforceatthesesamples. C9pointtruefrozenlinearresidualL2mN151:5actions7.452688,20actions1.144320,100actions.000114793;160:4.897254,.625738,.000021014. ThusFP32canresolvewellbelowmNhere; thisdoesnotproveouter/DAT/ALconvergence. SoftM×16at151reducesCto2.209246butincreasesbodyforce.411→.907Nandsoftmax44.54→61.92mN;firstframeC.150→79.154mN. Globalweightnotuniformlybetter.

4newfull480stepreplays, original20×5dtcontrols. Cpeakmmcurrent/seed:baseline.648/15.456,cm8.161/.660,softM×16 10.412/11.935. Existingto_length_unitAPI,gravity/cachelength/prismaticcontrols/feedforwardconsistentlyconverted;notfullkernelthresholdcovarianceaudit. Unitconversiondoesnotrobustlyremoveorderdependence. Original180–420transportguardcm7.865/14.370mm(pass),M×16278.750/35.024mm(fail),limit26.163mm. Rejectbothassimplyvalidatedfixes;donotadoptweight16. Productionunchangedallhashes. Outputtrajectory/model/motionSI;simulation-model/motionretainactualunits. Rawharnessfailurescorrected:currentseedinitiallyresolvedthroughdonorhook(samekernel),guardinitiallyincludedpostrelease;finalverifiedresultsusecorrectboundkerneland180–420.

Evidence results/franka-scaling-20261012/report.md,first-seed/divergence/frozen/verification.json,4fulltrajectories. Checklist:[x] existingpreconditioner/scales/mask [x] initialperturbationandtrajectorygrowth [x] frozenweights/precision/budgetsandfullunits/weighttests [x] distinguishrepresentation,budget,unitrelabellingandnonlinearconvergence [x] limitsrecorded. Noverifiedcoupledpreconditionerremedy;AUDIT-19/20remainopen. UseremphasismNimportanceisvalidaslocalphysicalerrorcriterion;simpleunitamplificationorglobalsoftweightdoesnotsatisfyit.

## Earliest normal-load split and velocity error (2026-10-12)

User stops scaling work and requests two unresolved upstream causes: earliest normal-load split; physical versus unconverged-displacement origin of in-plane velocity. Checklist: [ ] locate first right-finger load and split before known137 slip [ ] separate current gap/geometry, multipliers/stiffness, contact identities in normal-load difference [ ] audit exact displacement-to-velocity publication [ ] same-physical-time shadow refinements with original prior/inertia/control to quantify velocity sensitivity and convergence limits [ ] preserve production and original trajectories; report only supported attribution, no friction-omission conclusion. Reuse diagnostic, dual-state and runtime math contracts.

Upstream investigation evidence underresults/franka-upstream-20261012. Newallouter80–101tracescorrectearliestobservedrightnormalresponsefromoldframe-end89to88outer3; all26meshforceszeroat88outer0/1/2. Samekey(1,412,5670),ids167/166/1976/1978,lambda0/k1600atouter2; nextnormaldepth19.683235/19.121618µm,lambda31.478474/30.574054mN,bodyFnZ62.971909/61.168952mN(control/donor). Difference~.562µmgapandfreshALhistory, noidentitydrop. Fourgroupall16crossedinputShapleyfirstdelta−1.803092mN:history−.909792,geometry+.005269,softposition−3.378515,rigidposition+2.479945;unmatched0. Forceoraclemaxerror1.528e−5Nacrosstrace. Crossedevaluationisdescriptivealgebra,nophysicalhybridtrajectory.

Specificupstreamsolverpathlocated:88preload166has20zero-forcecontactrowswithnormalcurvature1600each,Hzzsum8367.90N/m. Contractcontact-storageexplicitlyprescribesepisode*katzeroactualforce;notnewunauthorizedcode. At88outer1original5actions,166ZphysicalRHS−.000216N,meshforce0,groundforce0;originaloperatorappliedtobody-onlydirectiongives−6.668285N,soft-only+6.834054N;fullcorrection+.643044mm,linearresidual−.165984N. Samefrozenequation100actionscorrection+.971232mm,linearresidual~−1.75e−6N. Noloadmatrixcouplingconveysbodyiterativemotionbeforefirstpositivenormalload;notjustRFseedmistakeornumericalproofdeletecurvature. Originaltrial166Z.499891→1.163847mmatouter0→2beforemeshforce;donor.499888→1.169833. Thislocatesinteractionbetweenapproximatecontactmatrixandfinite-iterationpublication;notsolelaterCbulgecausalproof.

Commitvelocityverified(anchor−oldq)/dt,101framemaxdifference8.382e−9m/s. Twohistories×5physicalstates88/89/98/136/151,14shadowbudgetbrancheswithfixedprior/inertia/controlto2000outer. Donor151Vy166/247/288mm/soriginal−2.979/−22.940/−39.976;2000inner20+.080/−28.052/−52.192;inner5+.054/−26.722/−49.503. Continuationaffectslocalvelocity5.11/12.22mm/s247/288butdoesnotremoveinplanecatchup. Control151247−68.963→−273.911mm/salsolargebudgetdependence. ALLlongshadowstillunconverged:donor151maxforce.117154N,torque.011223Nm,projection35.36µm,softmaxnorm.145166N;cannotreportphysical/errorpercentorcalllaststateexactreference. Past500outerfailurepersists2000. No friction-omission attribution.

Verification:4read-onlytracesq/posebitwise;14longshadowbranchesfullsnapshotrestorecontinuedbitwise;30earlylinearsystemprobesrestorebitwise;body/softactionlinearity≤1.124e−6N;sourcehashesunchanged. Checklist:[x] earliestnormalonset/split [x] sameidentitygeometry/historydecomposition [x] exactvelocitypublication [x] restoredsame-timebudgetcomparisonsandfailedconvergencelimits [x] productionpreservedandscopedreport. UnderlyingitemsremainOPEN:fullyconvergedreferenceandphysical/errorvelocityfraction;whyfullnonlinear/ALprocessfailsconvergence;causalnecessityofinactivecurvatureforlaterCbulge;verifiedremedy. AUDIT-19/20notclosed.

## Isolated zero-force mesh normal curvature removal (2026-10-12)

User authorizes proposed single-factor comparison: only in private diagnostic copy remove zero-force mesh normal curvature; same two RF seed orders and all physical inputs/budgets. Checklist: [ ] independent experiment contract before private patch [ ] verify only intended inactive normal block changes, active response/forces unchanged [ ] full480step paired original/modified and adjacent/interleaved orders [ ] compare right normal-load history, raw nonlinear residuals, C bulge and grasp transport [ ] verify source provenance, unchanged production and complete video [ ] report causal support or failure without production adoption. Existing AUDIT-19/20 stay open pending remedy verification.


Zero-force curvature comparison completed (results/franka-zero-force-curvature-20261012/report.md). Four480step runs, original20×5/dt/model/controls. Both original private copies reproduce saved q/pose bitwise.48same-input GPU response checks have exactly zero force/retained-coefficient error; modified response only removes inactive normal beta. Production source hashes unchanged; private source manifests differ only at intended tile_contact_slots macro. Initial duplicate TVM registration aborts retained; import TileLang before AOT fixes harness, no simulation results accepted from aborts.

At88outer0→2 original166Z control .499891→1.163847mm and interleaved .499888→1.169833mm while force0; modified .499891→.499723 and .499888→.492177mm. The identified pre-load lift disappears, but C peak88–180 current/interleaved original .647861/15.455674mm versusmodified .645111/17.365671mm. Order-dependent C maximum point-height difference14.955968→16.856096mm; finger9 maxpositiondifference12.412019→15.510952mm. Therefore inactive curvature is not necessary for the later C bulge in this comparison; removing it is not a robust remedy. Do not adopt in production.

Fresh same-stage residuals are mixed, not uniformly improved:151C9L2mN originalcurrent/interleaved9.619/16.542,modified21.556/12.029;160original5.598/27.101,modified10.445/7.870. Modified151FnZ42.18894/14.28164N still strongly diverges. Grasp180–420drift original4.390/5.362mm,modified4.597/7.367mm,allbelow26.163mmguard; this guard is not proof of physical correctness. Full241frame8.033s comparison video generated,180C and420transport images inspected. No performance inference from concurrent diagnostic timings.

Window correction: scaling report baseline .527mm actually measures151–180; consistent88–180 current baseline .647861mm at93. Corrected scaling table and corresponding record; unchanged trajectories, prior failure conclusions unaffected. Checklist:[x] experimentcontract [x] responseisolation [x] fourfullruns [x] normal/residual/C/grasp [x] provenanceandvideo [x] rejectunverifiedproductionadoption. AUDIT-19/20remainopen: full nonlinear convergence and physical/errorvelocitysplit not resolved.

## Motion-driving factors, user correction (2026-10-12)

User rejects convergence as the research target: identify which factors cause the observed motion. Checklist: [ ] trace physical loading, sustained in-plane motion and braking at166/247/288 in both histories [ ] decompose actual same-state forces into membrane, bending, their damping, mesh normal/tangent and ground normal/tangent; distinguish carry-over velocity and solver displacement [ ] verify force decomposition against actual RHS and unchanged original trajectories [ ] state which terms pull, oppose or transmit motion, and which causal claims remain untested. No higher solve budgets, convergence campaign, friction/material retuning or production changes. Existing franka-clamp-diagnostic velocity/history tracing authorization applies. Output results/franka-motion-drivers-20261012.

Motion-driver decomposition completed for both original histories, evidence results/franka-motion-drivers-20261012/report.md. Two180step read-only replays bitwise q/pose, production hashes unchanged. Independent FP64 membrane/bending/damping + recorded mesh/plane + inertia matches actual production RHS max3.072e−6N. Capture before_solve outer0/19 on80–180 and everyouter128–160; do not interpret outer as physical time. Motion comes from joint clamp drive transmitted through mesh friction to near cloth and membrane coupling to247/288 (zero direct mesh force on these two nodes across137–160). Ground load/capacity drops earlier in donor; driver/traction signs and earlier slip retained from existing loading traces.

Donor152–160 displacementYmm166/247/288−.0532/−1.0360/−1.8830; accumulated existing-velocity prediction−.0785/−1.1105/−2.0288, subsequent corrections+.0253/+.0745/+.1458. Corrections decelerate in aggregate; continued incoming velocity after boundary stops compresses outer cloth. This is update identity, not physical/errorpercentage or isolated-force impulse. Donor247/288maxmaterialdampingY152–160 only.002588/.002454mN vs membrane21.488/18.121mN; planeYmax9.657/95.392mN,loaded16/34outof180outerstates. Plane is not always absent; no friction-omission finding. Tiny strain-rate damping is measured, not proof of wrong material parameters. Prior151XYvelocityintervention supports causal importance of in-plane history.

Checklist:[x] loading/motion/brakinghistory [x] componentforcesandcarryover [x] RHSandtrajectoryverification [x] causalclaimsandlimits. Root cause/remedy remains open: why normal unloading diverges and triggers earlier slip. User explicitly redirects next work toward actual motion/load factors; the previous suggestion to make convergence itself the target is superseded. No production adoption or new convergence/parameter experiments.

## Earlier normal unloading and sliding, 2026-10-12

User: “查” following motion-driver diagnosis. Checklist: [ ] locate onset and sequence of earlier normal unloading around136–140, against control [ ] separate contact identity turnover, lambda/k/episode, geometric weights/normals and soft/rigid movement in actual normal-force changes [ ] trace finger pose/rotation and joint/contact force contributions to the movement [ ] verify force oracles, exact trajectory provenance and limits of crossed-state attribution [ ] report concrete motion/load mechanism and remaining causal gap. Reuse franka-clamp-diagnostic read-only history and contact tracing; no production change, no convergence/budget or material/friction experiments. Output results/franka-unloading-20261012.

Earlier-unloading evidence underresults/franka-unloading-20261012. Read-only full-contact trace moves observablebranch earlier: leftfinger clothnodes42/43/44 baseline form4.9–5.7mmridge at130,seed-orderstay~.5mm. At132sameleftcontact(0,1940,2)normal baseline( .015,−.440,.898)vsseed~(0,.006,1),leftnormal/tangentY−2.009/−1.060Nvs+.067/−2.621N. By136 totalcontactZ left/right baseline8.283/33.087Nvsseed10.699/30.744N:seedleft+2.417,right−2.343,total+.073N. Thus load redistribution precedes substantial totalunloading;leftsupportiscloth,notdirectfloor. This is upstreamleftgeometry,NOTreplacementoftheuser'srightCtarget.

Sameidentity rightnormal decomposition136delta−2.345N:history−2.286,geometry−.004,softpositions+.113,rigidpositions−.169;born/lostnet0. Shared perstepwarmstart.9405 verified,notuniqueseedfault. Within20outer rightnormalALdelta136baseline+1.6897vsseed−.1029N,140+.3841vs−2.5769N;actualgapupdatesdifferent,notidentityloss. Jointtargets/velocities/gainsidentical;armtargetsconstant124–144;state-dependentgravityfeedforwarddiffers(max126.00415,136.00091,144.02614Nm),notassumedzero. Wholeload/motion/controlarecoupled;didnotproveleftbranchalonecausesC.

Verification:final2×144stepq/posebitwise,sourceunchanged,500outerrecordspercase. rightforceoracle1.624e−5N,bothfingerforceclosure9.421e−5N,warmstart1.702e−6N,ALnormal2.113e−5N,26996historicalcomparisons. Harnessmissing__file__fixed. Discoveredoldfinishslotcaptureemptybecausecountreset;firsthistorysummaryREJECTEDanddisabled. Newfinishreadsinit'sactualslotindicesandassertsIDstable. DoNOTinferno-contactfromoldemptyfinishids. Priorfree-subspacefreezeclassificationneedsrecheckwithvalidslots;quickselectedcheckdonor155/156/159/160hasnomeshincidentonclaimedfreeIDs,control155previouslyfree206/207areincident;notusedinthisturn'sconclusions. RetainoriginalfailureartifactsandmainAUDITticketsopen.

Checklist:[x] unloadsequence [x] identity/history/geometrydecomposition [x] pose/joint/contacttransmission [x] independentoracles/provenance/limits [x] concreteupstreammechanismandremaininggap. Rootcause/remedynotcomplete:126–130leftedgecontact/shapebranchoriginanditscausalnecessityforlaterCstillunproven. No production, material, friction, or solver-budgetchanges.

## Actual capsule contact repair, authorized2026-10-12

User: “解决它”, referring to actual-contact capsule second-fold failure (AUDIT-15), after explicitly stopping C-bulge investigation. Checklist: [ ] reproduce current mixed failure [ ] identify initial grasp miss versus later loss in former centered experiments and actual primitive loading [ ] minimal authorized remedy, contract first if workflow changes [ ] original, far, mixed full1260-frame transport/release and active primitive checks [ ] preserve first600frames/native fast path and report measured limitations. No resumption of the cancelled bulge/convergence study, no material/friction/budget retuning or attachments. Reuse fold, primitive-geometry and rigid/contact contracts. Failed planner trials remain failed evidence.

Repair evidence in progress: read-only replays of final-mixed and final-centered-mixed reproduce all1260 q/pose frames bitwise. In the original mixed run, by840 the selected material patch is entirely beyond the actual pad tip (patch hand-Z121.2–131.0mm versus pad maximum120.7435mm), with zero bilateral force before lift. The former centered run initially grips but loses its patch around970–980. Its sampled outer19 capsule forces are zero during the inspected700–1260 interval; this is not an assertion about every intermediate outer or the first fold. The primary observed discrepancy is insufficient second-grasp insertion, not a demonstrated capsule-friction snag.

Private floor-clearance insertion uses the accepted600 patch and actual pad/finger collision geometry, with the existing0.5mm plane radius. Mixed planned handZ131.9785→121.2435mm; previous centered Z122.0050mm. New mixed full1260 transport drift is12.525mm(first) and2.998mm(second), versus474.563mm second-fold drift before. Ordinary new second drift6.340mm. Mixed video shows second lift, transport, opening and released settling. First600 q/pose/control remain unchanged within each scene. Updated fold contract before adopting only the geometric helper in examples/franka_fold.py; physics source untouched. Final far/native equality, production-reference equivalence and live response checks still pending at this entry. Snapshot multipliers are retained history; do not label them current primitive force.


Actual capsule repair completed: results/capsule-contact-fix-20261012/report.md, verification.json and live-contact-verification.json. Three full1260-frame cases pass transport and release; final movies reviewed. Original/far first and second drift4.390/6.340mm; mixed12.525/2.998mm. Production planner references bitwise match all tested trajectories. Each scene retains its original first600 q/pose/control; far and native full1260 soft q, corresponding rigid mesh vertices, pose and controls bitwise match. Verify harness initially compared different rigid vertex layouts without accounting for the four body0 routing vertices; preserved failure log, corrected body correspondence, no simulation change. Independent plane-distance oracle gives0.5mm; no-support-plane error checked.

Mixed live-response replay matches all1260 q/pose frames bitwise with src hashes unchanged. At before_solve outer19,21frames have loaded capsules, peak summed normal0.0439384N. Every sampled840–1080 frame retains bilateral grip (minimumleft/right0.876335/0.413598N);1116and1260bothzero after scheduled opening. End-of-frame snapshot lambda counts are history, not current force. This is a scene/demo grasp repair; primitive physics, native fast path and parameters untouched. No new performance claim. ruff check/format and diff whitespace checks pass.

Checklist:[x] exact failure reproduction [x] miss versus slip and primitive load [x] contract-first minimal geometry remedy in examples/franka_fold.py [x] original/far/mixed1260frames, actual lift/transport/release/video [x] first600 preservation, far/native equality and scoped result. AUDIT-15 done for the reproduced capsule fold. VISUAL-03 and AUDIT-18 remain open for unrelated historical issues; user explicitly stopped the C-bulge investigation, not resumed here.

## Capsule-induced cloth geometry visualization,2026-10-12

User asks how much cloth shape changed and requests visualization. Checklist:[ ] compare saved original/mixed frame600 before second-grasp replanning in common world coordinates [ ] quantify corresponding-material-point displacement separately from patch-center translation and patch-relative shape [ ] render full cloth and second-grasp patch at shared scales with source/units [ ] inspect output. Read-only saved-trajectory analysis; no new simulation, production or physics changes. Output under results/capsule-contact-fix-20261012/geometry-comparison/.

Visualization completed and inspected: geometry-comparison/cloth-frame600.png and grasp-patch-frame600.png; measurements.json stores actual vertices, hashes and metrics. Same initial soft positions and first600 hand/joint references verified. At600: corresponding point displacementmean20.04085mm,RMS20.70489mm,p9530.90576mm,max39.44377mm. These are positions, not strain. Whole-cloth optimal proper rigid alignment leavesRMS19.80432mm (thus not merely overall translation). Selected9point patchcenter deltaXYZ−13.07937,−12.13056,+1.94668mm,norm17.94464mm. Center-only alignment RMS8.66753mm includes local rotation; optimal proper rigid alignment requires73.87874deg and leavesRMS3.27678mm,max7.23209mm. Rotation orthogonality and det+1 verified; this is snapshot registration, not inferred temporal angular displacement. Patch rawheight native4.55490–13.70719mm versusmixed2.89897–18.12389mm. Figures distinguish raw world position, rigidly aligned local shape and per-material-point height. Fullcloth height is explicitly visually exaggerated2×, common across both scenes; patch3D axes haveequalmetricaspect. Initial overlapping footer corrected and both finalimages visually inspected. Checklist:[x] common-coordinatecomparison [x] position/translation/rotation/shape separation [x] sharedscalevisuals/provenance [x] visualinspection. No simulation or production changes; cancelled upstream bulge study not resumed.

## Capsule fold timing comparison,2026-10-12

User asks whether runtime increased. Checklist:[ ] same-device production original/far/mixed full-step timing at matched physical frames with restored state per repeat [ ] verify replay states against saved corrected trajectories [ ] separately time one-time second-grasp geometry [ ] distinguish added-geometry overhead from actual-contact workload and avoid comparing to historical burst/45grid timings. No production changes. Use saved41grid,W1,20×5RF,dt1/120 models/controls and installed AOT; record GPU graph and complete-step host timings, exclude planner/data exports. Output capsule-contact-fix-20261012/timing. Follow existing restored-frame measurement contract; original/far/mixed are this fold fixture, not CoACD replacement.


Timing comparison completed: capsule-contact-fix-20261012/timing/report.md. RTX4060Laptop,W1,41grid,20×5RF,dt1/120; serial scenarios, same productionAOT. Restored complete state per trial,2warmup+9measured GPUgraph repetitions at144/600/960/1200. Native medians6.193/12.695/13.310/29.031ms; far7.031/13.877/14.853/27.716; mixed22.574/32.307/34.599/58.056ms. Fullcontinuous31–1260GPUmeans13.992/14.746/34.566ms. Exact measured/final q/pose references and unchanged matching sourcehashes verified. End-of-sequence native144 recheck6.410ms; thermal/desktop noise makes small differences uncertain but does not explain mixed2–3.6×cost. GPUgraph timings exclude countreset/hosthealth/control/planning/export; hostcomplete/rawsamples also saved. Not a45grid/burst comparison or per-kernel attribution.

New one-time grasp geometry CPUmedian.272–.316ms. Entire mixed second_fold planning including IK singlebefore/after13.645/12.873s, new references bitwise verified; not a stable planning-speedup claim. No perstepkernel change in grasp repair. Checklist:[x] matchedframe/restoredstatetiming [x] bitwisereplay [x] separategeometryandIKCPUcost [x] scene/overhead/scope distinction. Actual-contact capsule performance remains unresolved; do not conflate the now-working grasp with fast primitive handling. No production edits during benchmark.

## Native dense-contact assembly investigation,2026-10-12

User: “之前你说即便是无胶囊 接触装配依然有很大问题会极大地拖慢计算。我已经看出来。这块必须解决。查”. Checklist:[ ] profile current no-capsule production frames144/600/1200 and distinguish search/geometry/publication/assembly/actions/DAT [ ] measure actual live CSR degree/work and repeated traversal, not just row totals [ ] map dominant costs to source and separate current native path from earlier BSR contact_bsr_finish finding [ ] identify evidenced minimal remedy with preserved equations/order/physics and its validation gate. Scope current diagnosis; no contact pruning, changed physics, solver budget or speculative production edits. Prior BSR record atlines675ff refers to an isolated old45grid burst replay, not automatically this41grid native run. Relevant contracts runtime, local-only-pcg, solver-layout-design, multi-rigid-body and contact storage; existing restored-state profiling applies. Evidence results/native-contact-assembly-20261012.


Native dense-contact diagnosis completed: results/native-contact-assembly-20261012/report.md and raw3Nsightprofiles. Current no-capsule41grid,W1,20×5RF frame1200GPUkernel sum24.513ms: contactrefresh7.688,search/DAT7.649,localPCG7.746; initializerassembly1.599ms only. HistoricalBSRcontact_bsr_finish is not this executed native path. All3profiled frames144/600/1200q/posebitwise.

Explicit defect: kernel_api.py:797 limits response_geometry to4blocks whenever n>1024; actualgrid4×128,76registers,localbytes0 on24SM. At1200,20outer687195candidatevisits(VT89536/EE597659),26057–66488perouter,51–130serialpasses/thread. Runtimejobs-only same-input probe4/24/48/96/128/4 gives geometry4.043/.901/.593/.460/.415/3.997ms. Fullrecapturedgraph4→128→4 median26.293→22.378→28.639ms; finalq/pose and identity-ordered contactkeys/ids/weights/data/state/episode allbitwise. Installedproduction/sourceunchanged. This is a verified single-frame scheduling remedy, not production adoption or W8/fulltrajectory acceptance.

Otherwork:1200outer19 all14440rows clothself,57760CSRcorners,1492activevertices,maxdegree105,2contactworkers pervertex,100contactactions perphysicalstep. Ordinary+RF material/contactfusedaction4.149ms,notpurecontact-onlyattribution;CSRorder1.126,publish1.356ms. Only59currentlyforcedrows butall14440nonzeronormaltangent;zerooperatorrows0 across20outer. Exactzero cornerweights4.16%,notdominant. No contactpruning or material/budgetchanges. No unsupported claim that bandwidth/registerspilling alone explainsremainingtime.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| NATIVE-PERF-01 | P1 | Large native scenes force candidate geometry into4blocks and serialize dense queues | kernel_api.py:797; frame1200 jobs/graph bitwise probe, geometry4.0→.415ms | Remove arbitrary vertex threshold through existing jobs ABI; verify sparse/dense,W1/W8 and full trajectories before promotion | done | |
| NATIVE-PERF-02 | P2 | Dense native contact CSR consumption/order retains long serial owner loops | degree105,two workers; init1.599ms,fusedactions4.149ms,order1.126ms | Profile and optimize existing owner traversal while preserving operator/history/order; do not prune zero-force rows | open | |
| NATIVE-PERF-03 | P1 | Local dirty changes trigger whole-cache scans/copy/scatter; large conservative cache is re-filtered every DAT advance | growth-causes.md; frame1200 cachefilter2565799,commit2077533,scatter2199590 entries; phase19only4dirtyvertices | Reduce repeated global traversal within retained DAT coverage contract, retaining conservative correctness | open | |
| NATIVE-PERF-04 | P2 | Response hash bucket count scales with vertices, not response population; linked-list work expands with dense self-contact | 1979buckets,phase19 18241stagedrows,medianchain9,max32;publishedrowsalone>=151453chainvisits | Profile bounded bucket/lookup scheduling within existing response owner, preserve identity/equivalence/history | done | |
| NATIVE-PERF-05 | P2 | EE directional storage repeats geometry and scans, and retained episode rows remain in all solver passes | phase19 26260queue/14809undirectedpairs;5476of14440liveoutside1mmbirthrange | Establish DAT direction/degenerate-normal equivalence before any sharing; preserve episode operator, no blind pruning | open | |

Checklist:[x] currentnative stageprofile [x] liveCSR/candidate/repeatedwork [x] currentnative versus historicalBSR/source mapping [x] isolated minimaljobs remedy and explicit promotion gate. Diagnosis complete; productionperformance repair remains open, no implication that isolated4block correction fixes every bottleneck.

## Follow-up: account for the remaining 22.4ms,2026-10-12

User: “这还是不行 这差太多了 22.4ms？哪来的？” Checklist:[ ] attribute the same128-block frame1200 CUDA graph [ ] distinguish measured kernels, GPU gaps and baseline/state/backend scope [ ] identify residual dominant work without calling the performance repair complete. Read-only profiling with existing isolated runtime jobs override; no production or physics changes. Previous eager24.513ms decomposition is not an exact partition of the22.378ms graph sample.

Follow-up completed with same corrected128-block full CUDA graph, graph128.nsys-rep/sqlite, graph128-calls.json and graph128-attribution.json. Each replay1726kernels, exactly1682native nodes match capture calls in single-stream order; order_contacts_kernel positions and geometrygrid128 checked. Three graph GPUspans22.945077/22.614516/21.799441ms,mean22.453011. Mean kernel groups: DAT/search8.169959ms,contactrefresh4.462273,localPCG8.171701,dualstate.949281,body.369814,joint.154581,unlabellednative.066975; remainingTorch kernels.035753,interkernelgaps.072675ms. No CPU-launch starvation explanation for this graph. Same-run untraced nine-event median23.308992ms (range21.828447–23.931328), consistent timing variation; original22.378304ms remains its own previous median, not rewritten as this new mean.

Remaining major kernels: ordinaryfusedaction3.695703ms,retainedfilter1.884955,initializerassembly1.797233,EEquery1.713842,responsepublish1.620081,CSRorder1.180674,retainedcommit1.164793,contactJpcache.921144,RFfusedaction.820311. Assembly alone is1.797ms; calling the entire22ms “contact assembly” is inaccurate. q/pose reproduce savedframe1200bitwise. Graph128measurement is current41grid native W1 dense self-contact state, not historical45grid burst or sparseframe144baseline. Measuredwork growth does not establish its necessity or justify the remaining cost. Checklist:[x] correctedgraphattribution [x] kernel/gap/scope distinction [x] residualcost identified. NATIVE-PERF-01/02remainopen; no production change or claim of completed performance repair.


## Sparse6ms versus dense22ms stage comparison,2026-10-12

User: “分项时间对照6ms阶段”. Checklist:[ ] profile native no-capsule frame144 with identical128-block override and graph-node attribution [ ] compare matching stage groups and detailed dominant costs with frame1200 [ ] verify savedstate q/pose and report timing scope. Reuse existing isolated profiler; no production or physics changes.


## 第144帧与第1200帧同口径比较

Native41grid W1、无胶囊、20×5 RF；两者response geometry均128blocks，恢复同一帧状态，完整CUDAgraph三次trace均值。位置和刚体姿态均与各自保存轨迹逐位相同。

|阶段|144帧ms|1200帧ms|增量ms|
|---|---:|---:|---:|
|搜索及DAT缓存|1.548|8.170|6.622|
|接触响应及索引整理|0.596|4.462|3.866|
|装配与求解|3.399|8.172|4.773|
|其他及间隙|1.107|1.649|0.542|
|总计|6.650|22.453|15.803|

装配子项0.503→1.797ms，已包含在装配与求解中。144帧39–47条接触、无布料自接触；1200帧14438–15414条接触，全部布料自接触。并非burst路径比较。第144帧trace第三次出现同一stream相邻时间戳累计4.384µs重叠；节点顺序仍单调，按区间并集计算gap并单列重叠，不能把原始kernel总和当无重叠墙钟时间。其三次平均影响仅1.461µs。原无重叠assert失败保留为诊断事实，未改模拟结果。

Checklist:[x] same128block sparse graph [x] comparable stage decomposition [x] bitwise scenario state and scope. NATIVE-PERF-01/02 remain open; no production change.

## Per-stage growth and candidate necessity audit,2026-10-12

User: “基本上每个部分的时间都暴增了 每个步骤暴增的原因写出来，特别是候选数量是否太多”. Checklist:[ ] read-only same-state census at144/1200 of BVH outputs, retained cache, filtered queue, staged responses, live rows/CSR [ ] quantify duplicates, conservatism and repeated processing without assuming all candidates unnecessary [ ] connect every growing stage to actual loop/work structure [ ] verify unchanged q/pose/source, preserve failures and distinguish measured cause from unproven hardware hypotheses. Current stage timings use matched128-block graphs already verified. No production/math/physics changes. Initial census harness failed before measurement because RuntimeBatch does not own search_motion; corrected reference to grouped.batch owner, preserving failure as harness-only issue.


Per-stage growth audit completed: results/native-contact-assembly-20261012/growth-causes.md,frame144/1200-work.json,candidate-distance-audit.json,live-distance-audit.json. Matched128block timing unchanged; all census replays q/pose bitwise/sourceunchanged. Cachefilter actualentries9561→2565799;oldcachecommit3646→2077533;scatter4101→2199590. Globalcache update9→18of21rounds. BVHquery VT3438→44367,EE8466→147912;20responsequeues4466→687195. DATexactaccepted4445→649010,activepropagation177→17129,both2passes. SoftCSRcounts1934→1176632 over20outers;100actions read9670→5883160 incidences. Sortchanged15→20rounds;phase19birthonly2contacts yet57760incidencesparticipate.

Candidate excess differentiated: physicalmargin1mm/slack1mm; cache separation includes2slack timesaxisL1. Densephase19cache122066,99213outsidecurrentDATradius(81.3%);screenedqueue26260,3407outsideexactDATradius(13.0%),11451additionalreverseEEdirections(43.6%),14809undirectedgeometricpairs. No same-direction duplicate keys. Initially66488queue/66438insideDATradius,22646insidephysicalmargin;DATradiusmedian2.142mm,max3.334mm due motion. Thus maincacheexcess is conservative padding/reuse plus direction copies; screenedgeometrylargely trulynear, not proof that every candidate is unnecessary. Cannot delete conservativecache orreverseDATrecords withoutcoverage/equivalenceverification.

Episodeeffect: densephase19live14440 =8964within1mmbirthmargin+5476outside(37.9%). Outside rows remain byexistingepisode contract, not new collision discoveries. Hash1979bucketsunchanged;18241stagedrowsmedianchain9/max32;publishedrowsalone151453chainvisits,allrowsupperbound206749. Zerooperatorrowsremain0fromearliercensus. Do not equatecurrentlyzeroforcewithunnecessaryoperator.

Verification:8CPU FP64 candidate-distance snapshots reproduceGPU DATacceptedcounts exactly,allqueuekeysfoundindecodedcache;6final-live snapshots uniqueidentity/countmatch andCPU/GPUdistanceerror<6.2e-10m. Initialharnesswrongowner attribute errors notused;correctedretained_dat owner. v2livecapturebeforebirthcouldindexslot=-1;rejectedthatliveview,movedtocheckedafterbirthCSRstageandreplayedbothframes(v3). Sourceunchanged. Fixed-sizeclear_reset/trial_step/bodypublish timingincreases remainunattributed;notinventedcandidatecountcause. ExistingNR/kernelstageprofiles retained, no newhardwarecounter claim. Checklist:[x] allworkcounts [x] duplication/conservatism/repeatseparation [x] majorstage causesand explicitminorunknowns [x] bitwise/source/oraclevalidation. NATIVE-PERF-01..05remainopen for verified performance remedies; no productionchange.


## Production performance optimization, authorized2026-10-12

User: “优化”. Authorizes implementation to remove redundant work in the existing native contact framework, keeping physics/DAT/AL/episode/solver budgets and triangle fast path. Checklist:[ ] contract first [ ] snapshot current dirty source/native library [ ] optimize existing candidate/response/CSR ownership with minimal code [ ] exact frozen/contact/candidate equivalence including sparse/dense and W1/W8 [ ] full original/far/capsule trajectories and complete-step timing [ ] adopt only verified improvements and report remaining bottlenecks. No new primitive kernels/managers or altered material/friction/contact count semantics. Backup results/native-contact-opt-20261012/before. First changes: runtime queue scheduling without vertex threshold; warp aggregate existing retained cache counters; cheap hash mismatch rejection before response identity/geometry loads; preserved CSR skip for proven unchanged vertex spans.

Implemented first batch in four production Python sources, keeping existing AOT ABI/launch count. Runtime scheduling broadens actual-row workers; retained commit warp-aggregates row/group atomics; response hash mismatch exits before identity/geometry comparison; force-only reverse EE exits before slot lookup; preserved CSR skips unchanged no-birth spans. Existing contact-order oracle extended to preserved large-vertex W1/W8 and graph replay. Baseline full replay harness first version repeatedly decompressed NPZ arrays during checks; interrupted that slow run, preloaded reference arrays once, and restarted. Timing remains GPU graph only; interrupted samples excluded from comparisons. No numerical formula edits.

First batch full1260 control replay: every frame q/pose bitwise, canonical contacts at144/600/960/1200 bitwise. Same-run restored1200median29.456→22.426ms; sparse1446.101ms. First-batch Nsight mean18.862ms (distinct traced sample): retained filter .341ms versus prior1.885ms, response publish1.719ms still dominant. Expanding existing response hash heads from vertex count to physical response capacity under unchanged exact comparison and existing clear boundary. CSR oracle initially failed because legacy fixture omitted runtime packed header; initializing the header fixes all five W1/W8/large-preserved tests. This was a test fixture defect, no production workaround.

### Tightened acceptance: complete physical step below7ms
User: “还是不够 我的要求压缩到7ms以内”. The previous maintenance batch is not completion. Target the same dense native Franka41grid,W1,20×5RF,dt1/120 full physical step; retain full sparse/dense and capsule checks. Matched alternating graphs at144: original6.212ms, geometry128-only6.198, new6.199. At1200:26.025/22.395/18.639ms, all restored q/pose/canonical contacts bitwise. Full original/far/mixed1260-frame replay and candidate/cache-bit equivalence pass. Next isolate existing contact worker layouts and CSR owner scheduling; no reduced budgets, contact deletion, changed friction/episode or acceptance. Existing contact lane redistribution contracts allow fixed floating summation changes only with operator and trajectory verification; do not present them as bitwise equivalence. The7ms ticket remains open.

Contact-action4-worker trial: existing native variant, frozen operatorrelativeL2 error8.81e-8, complete step21.205→20.889ms in that trial, q drift1.85µm. Not promoted: gain too small against7ms target and changes finite-budget results. Implementing integer-only8-lane preserved CSR compaction/order publication under existing boundary; floating reduction unaffected.

8-lane integer CSR first build rejected a reused TIR variable name (`offset` shadowed across loops); renamed survivor-local variables, second build succeeds. Runtime oracle and full replay acceptance pending; no evidence yet that this change reaches7ms.

NCU counter capture denied by driver (ERR_NVGPUCTRPERM); no privileged workaround or unsupported bandwidth claim. Use frozen action component ablation plus Nsight Systems. Existing material-state experiment already authorizes contiguous and strided layouts; compiling explicit contiguous variants, keeping automatic production PreparedMaterial.supported unchanged until measured full-step acceptance.

Privileged single-action NCU capture authorized by user; no driver permission change. operator-root.ncu-rep/details: 212 blocks x32threads,78registers,zero spills,13.91% achieved occupancy,DRAM13.65%,L2 hit92.12%,long-scoreboard67.9% of warp instruction intervals. Replay74.75us is NOT production timing. Frozen component ablation:full55.398us,no-contact11.295us,no-material50.186us. Contact gather latency dominates; defer/revert the unused W1 prepared wrapper change (no variants were compiled). Existing center-packing variants2/4 will be measured as isolated operators before any scalar-product layout or production promotion. Integer8-lane CSR control1260frames q/pose and sampled contact fields bitwise PASS; far/mixed validation pending.

Existing center2/4 operator-only variants produced bitwise actions but no reliable improvement (centers8/4/2 median48.886/51.466/49.480us); not promoted. Probe cache reuse slack0.25mm using existing public constructor parameter, preserving physical margin/DAT equations and all budgets. This is a diagnostic parameter sweep, not a default change; full trajectory/contact equality is required before interpreting smaller cache counts as harmless.

Private two-incidence lookahead isolated artifact preserves frozen action/products bitwise,52.808→52.142us median (~1.3%, within timing variation); not adopted. Coordinate-parallel contact gather trial uses the same two incidence stripes and per-coordinate scalar order inside the existing fused block; separate artifacts only. Full mixed-capsule1260 replay for integer8-lane CSR now passes q/pose and sampled contact fields bitwise too. All three scenarios are verified; no7ms claim.

Coordinate-distributed cached action preserves output/products bitwise but regresses54.252→59.382us; not promoted. Recovered dense BSR diagnostic frozen native5103DOF operator has339429nonzeros. First scaffold run stops checking an unused legacy fused-kernel148197B shared requirement before selecting BSR; that is not evidence the BSR solver fails. Diagnostic scaffold now disables that unused legacy launch explicitly and retains every selected BSR/CSR resource and coverage guard. Production code/defaults unchanged.

Dense BSR scaffold second run reaches a real guard: coefficient-owner row extent exceeds256threads. Separate diagnostic BSR and scalar-CSR artifacts now choose warp-rounded owner blocks up to1024 from actual structural row width; only the original first256threads produce eight-contact scratch, all coefficient owners join original barriers and accumulation order. Matching host1024 guard retained; default installed artifacts untouched. Matrix/CSR/full-frame acceptance pending. Integer CSR matched full-step144 serial6.155 vswarp6.325ms (noisy sparse samples need kernel-level follow-up),1200serial17.704 vswarp17.245ms,all outputs bitwise.

Dense BSR scheduling diagnostic builds pass; selected CSR shared94432B,BSR65152B,20420unique blocks,735120numeric bytes,one resident CTA/SM. Frozen matrix relative error vs scalarCSR7.906e-10,RHS exact,displacement3.508e-7,history1.148e-6,deterministic. Full-frame trial FAILS symbolic coverage guard2226 accesses; no complete BSR timing is accepted or claimed. Native-trajectory symbolic union is insufficient for BSR numerical trajectory; dynamic topology publication remains unresolved. Experimental source/binaries remain exclusively under results/native-contact-opt-20261012/dense-assembly and dense-burst. No production BSR/CSR source changes made.

Scoped tickets NATIVE-PERF-01 (arbitrary4-blockgeometry schedule) and04 (vertex-sizedresponsehash) now marked done: full original/far/mixed1260 trajectories, canonical contact/candidate/cache equivalence, W8 integration and matched sparse/dense tests pass. Overall7ms target and tickets02/03/05 remain open. This completion does not imply candidate counts fell or total performance is solved. Sparse144outer19 integer-order isolated alternating oracle:4.586→3.550us,all arguments bitwise; the one noisy full-step sparse median is not evidence of a sorting regression.

Dense1200outer19 integer-order kernel50.176→33.290us median,all arguments bitwise; complete alternating frame17.704→17.245ms. Three1260-frame trajectories and canonical contact snapshots pass after this change. Rejected center-packing,lookahead,coordinate-lane andslack probes are not selected by production. Current source fingerprint/source-onlydiff:source-through-warp.json,changes-through-warp.patch.7ms target not met; no claimed whole-run7ms or accepted denseBSR timing.

Final mixed W8 six-frame state/contact comparison with originalbefore passes after8-laneCSR. Removed12rejected contact-worker/center-packing variants from installed dispatch manifest; archived artifacts/metadata underrejected-layout-artifacts for reproduction. Production numerical source and selectors are restored; no experimental BSR,lookahead,coordinate kernel selected. Syntax/lint/diff checks pass.7ms remains explicitly unfinished.

Post-cleanup compiler-free regression PASS: grids43/45,W8,463installedartifacts,zero compilerimports/subprocesses. Final nine changed production source files plus contact-order test pass Ruff; gitdiff --check passes. Latest matched dense complete-step17.245ms is a single frozenframe1200 metric, not all-frame maximum or continuous mean. User7ms requirement remains unmet.

## Incremental DAT groups and live BSR, authorized2026-10-12
User: “都做”, accepting both specific proposals: (1) rebuild only affected DAT cache groups while unchanged groups remain in place, retaining required current-geometry screening; (2) assemble once per outer and reuse BSR in the repeated solver, with complete dynamic contact coverage instead of prerecorded-trajectory topology. This authorizes implementation and production adoption after verification. Full7ms dense-step target remains unchanged. Checklist:[ ] backup current verified sources/artifacts [ ] component contracts before code [ ] conservative both-endpoint group invalidation and stable grouped storage [ ] dynamic BSR symbolic coverage from current live contacts [ ] existing material/contact/RF/budget preservation [ ] mathematical/transition/fulltrajectory/W1/W8 oracles [ ] matched complete-step timing below7ms. Backup results/incremental-cache-bsr-20261012/before. No agent delegation requested.
Design under inspection: stable pages owned by the existing GroupedCache, conservative vertex-ID bucket dependency bits per group, and device-only free-page allocation across existing kernel boundaries. Bucket collisions only cause extra refresh; they must never suppress a dirty dependency. Query arrivals into a previously clean group require retaining its existing clean rows before republishing that group. All old/new pair identities and cached-axis bits must match canonical baseline sets; no stale-pair retention or radius changes. For BSR, compute current adjacency from static material topology plus full live contact support on GPU; static CPU planning may describe materials and DOF partitions only, never future contact pairs.

Implementation/verification through2026-10-13 00:10: stable grouped pages implemented in the existing owner, no new primitive geometry/response stages. First32-row/128-bucket version passed full control1260 q/pose and sampled canonical contacts bitwise. Full cache/queue identity and cached-axis multisets at1200phases0/1/19/20 also match original (`cache-oracle.json`). Phase19 old rows scanned34019 vs122110, copied33975 vs121149; phase1 scanned19352 vs121804. Clean sweeps leave stale diagnostic counters: their displayed rawcount is totalcount, NOT actual copies; control0 gates all rebuild stages. First matched full-step version regressed18.325→19.416ms; warp-aggregating retained/mask atomics alone did not fix it (18.541→19.704ms). Not performance-accepted. Current revision tests16-row pages and1024bucket bits to reduce padding and false dirty groups. Initial shared AtomicOr address-space fault was removed using warp ballots; freshprocess2frame check and1260trajectory then passed. All failed measurements retained.

Dynamic BSR now has an explicit `install_live_bsr` owner inside the existing local RF owner, device current-CSR adjacency/prefix/column/ref publication, static material-only planning, same20x5 RF budget, no recorded future contact support. New offline artifacts `live_assemble`, `live_assemble_analytic`, `live_burst`; no runtime compiler. Current integration explicitly supports W1 membrane/bending with rigid bodies; unsupported batch/condensed/tet cases reject installation, and default solver is not switched. Each coefficient lookup/capacity failure feeds native PCG diagnostics; graph trial acceptance must reject it. All buffers join existing batch snapshots. Matrix storage has a finite topology/contact-capacity upper bound; current large preallocation remains an optimization limitation.

Fresh dense1200outer4 native RHS/history reproduced bitwise. Free-DOF BSR oracle passes: initialblock-tiling matrix relative1.578e-8,maximumabsolute.02734375; RHSmaximum4.292e-6; displacementrelative6.043e-7,maximumabsolute9.895e-10m; historyrelative2.10e-6. First naive frozen state.pt restore had wrong joint/body state even for native RHS (12792.616 discrepancy); rejected and replaced by fresh full simulation replay. Unprojected matrix comparison included nonzero input basis at the fixed base and failed. Actual solver directions/history/displacements have six exact-zero fixed DOFs; compare the projected free operator, while retaining explicit fixed-zero checks. This is not deleting a moving-body coefficient.

Full20outer dynamic BSR frozen144/1200 replay has zero missing adjacency and deterministic repeated q/pose. First implementation regresses dense18.466→46.366ms; sparse6.076→5.843ms; qmaxdelta1.994e-6m at1200. Nsight (`bsr-profile.nsys-rep`, `bsr-kernels.csv`) identifies live_contact_finish31.075ms/20calls vs cooperative solve1.491ms/20calls. Repeated contact producer batches and coefficient tiling, not solve bandwidth, dominate. Independent coefficient owners cut total dense to24.656ms vs matched native21.761ms but still rejected for performance; free operatororacle1.533e-8,displacementmax1.106e-9m. Current revision shares each slot/ID gather across an owned3x3block; evaluation and complete-step tests pending. Neither dynamicBSR nor incremental cache is performance-accepted yet;7ms requirement remains open.


2026-10-13 terminology/baseline correction requested by user (“我们原来不就是BSR吗？”): confirmed resident-burst-experiment.md:1-3 explicitly records accepted BSR+burst on2026-10-11; BSR is not a new algorithm introduced by this follow-up. Current bsr-matched.py:11-12 installs native dual-state local PCG, saves its initialize/solve and only substitutes LiveBSR for comparison graphs. Thus recent native17–22ms measurements are not the previously accepted BSR+burst baseline. Prior statements contrasting an “old native framework” with “new BSR” conflated historical acceptance with the selected benchmark backend. Restoring/dynamically covering the accepted BSR path must be distinguished from inventing BSR; performance parity with the actual accepted backend remains unverified. No code change in this clarification.


## Sole BSR + burst backend, authorized2026-10-13
User: “你直接删掉native Pcg 只保留bsr+burst”. Checklist: [ ] remove native LocalPCG and RF execution/orchestration, [ ] construct BSR directly at the existing public entrypoint, [ ] retain shared body force/inverse and dual-state/DAT/AL semantics, [ ] verify free operator, dynamic contacts, complete grasp, graph reset and independent worlds, [ ] report performance separately from backend deletion. Reference contracts: local-only-pcg, local-pcg-residual-forwarding, dual-state-local-pcg, resident-burst-experiment, multi-rigid-body-proposal. Math remains residual-forwarding-experiment and multi-rigid-body-proposal. Backup results/bsr-only-20261013/before. Scope is solver replacement, not deletion of shared material/body mathematical helpers or the separate VBD method. BSR currently uses contiguous per-world arrays; multiple worlds will use existing independent runtime batches with group_size1, explicitly documented rather than a hidden native fallback. Tetrahedral/condensed MPM operators lack BSR assembly and must fail before running rather than silently lose terms. Neither this authorization nor removal establishes the7ms target.

BSR-only implementation: removed LocalPCG/LocalResidualForwardPCG/ResidentLocal execution owners; removed standalone native vector/reduction/RF/resident/body-action programs and prepared-material owner; retained shared constitutive/contact/inverse algebra and VBD.157 native dispatch entries retired from installed manifest/production selection. New BSR owner directly owns vectors/history and binds shared rigid force/inverse assembly without native action registration. Existing public installer names retained. Dynamic BSR fixed-row projection and current-RHS publication added; empty material/body scenes guard zero-sized launches. Burst diagnostics now latch invalid seed/curvature, with fixed rows excluded from actions; soft-only avoids body-only convergence threshold. No physical law or iteration reduction.
Checks completed: check_bsr_only.py RFoff/on FP64-reference displacementrelative9.01e-8/9.68e-8; fixed displacement/history/residual exactlyzero; overflow stops solve; NaN RHS diagnostic; compilerimports/subprocessesforbidden;8 independent pure-rigid worlds eager/captured bitwise. check_rigid.py8world3frames passes. Ported body operator/RFconvergence tests to BSR: ordinary/analytic couplings and inertia gradients pass; solutionmax4.26e-8/1.55e-7; parallel-history/independent/zero-RHS RFchecks pass. Initial selection cleanup incorrectly classified VBD pcg=False as native; restored all VBD entries before checks. Soft-only tiny-scene test found missing precompiled query variants, added and built the two unchanged geometry variants offline.
Full control comparison uses saved pre-deletion Python wrapper with the same BSR CUDA arithmetic, then direct owner. This isolates removal of native construction, NOT historical6.42ms BSR parity. Before1260steps completed with zero diagnostics; sparse1447.686ms,dense120013.460ms (unmatched thermal samples). Its trajectory differs substantially from the saved native-PCG trajectory (max0.390041 model-coordinate units); therefore this is not proof of old native grasp quality or historical accepted BSR continuity. Direct-owner bitwise comparison remains running. Performance7ms and full physical quality stay open.

Final BSR-only deletion validation2026-10-13: control1260 direct-owner q/pose matches the pre-deletion BSR-wrapper replay bitwise at EVERY frame; zero diagnostics and deterministic repeated captures. This is the same newly built BSR CUDA arithmetic on both sides, proving removal of native Python construction did not change that BSR trajectory. It does not compare to the historical6.42ms indexed128 frozen implementation. Mixed capsule1260 completes finite/zero-diagnostic, but no before-wrapper mixed trajectory equivalence is claimed. Relative to saved native trajectories, maximum q differences are control0.390041 andmixed0.148189 model-coordinate units; full grasp-quality equivalence remains unresolved and is not asserted. Own-trajectory event medians: controlframe1448.121ms,120012.235ms; mixed14429.032ms,120033.001ms. These are not same-state native performance comparisons or7ms acceptance.

Compiler-free library checks pass308artifacts; complete43/45grid scenes8worlds pass with zero compiler imports/subprocesses, all eight worlds using independent contiguous BSR batches.157 retired native artifacts physically moved out of production artifact directory into results/bsr-only-20261013/retired-artifacts; no native selector/fallback remains. Shared VBD/material/contact/body force algebra is retained. Ruff and gitdiff--check pass. New current tests check_bsr_only, adapted body operator and RFconvergence replace native-specific execution assertions; historical native-only profiling scripts are not current-backend tests (documented in tests/performance/README).

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| BSR-ONLY-01 | P1 | Native PCG remained constructed and selectable before BSR attachment | Direct BSRBurst installation; oldLocalPCG/RF/resident owners and157 native artifact entries removed;1260control before/afterBSR bitwise | Keep sole BSR + burst execution | done | user explicitly requested deletion |
| BSR-ONLY-02 | P1 | Tetrahedral and condensed MPM terms have no BSR assembler | Pre-install tet rejection and MPM bridge NotImplementedError; no silent term loss/native fallback | Implement and verify these BSR contributions before restoring those workloads | open | |
| BSR-ONLY-03 | P1 | Complete BSR trajectory differs from saved native grasp; historical accepted BSR fulltrajectory continuity not established | control/mixed1260 qdelta0.390041/0.148189; zero diagnostics alone insufficient | Validate physical grasp quality against the intended historical BSR baseline | open | |
| BSR-ONLY-04 | P1 |7ms remains unmet and packed-W8 throughput not restored | OwnBSRtrajectory densecontrol12.235ms,mixed33.001ms; W8 functional tests use8 independent batches | Benchmark matched accepted BSR state and reduce actual symbolic/numeric/nonlocal cost | open | |

Deletion checklist:[x] native execution owners/programs removed [x] direct sole BSR entry [x] shared rigid/state/DAT/AL interfaces retained [x] free-DOF/RF/failure/capture/world checks [x]1260control before/afterBSR equality [x]1260capsule finite/diagnostic check [ ] historical full-grasp physical equivalence [ ] matched7ms [ ] tetrahedral/MPM BSR support. Backend deletion is complete; original performance/physical-quality requirements remain explicitly open.


## Current BSR + burst cost attribution,2026-10-13
User asks precisely why a few thousand extra contacts cost so much. Read-only diagnosis of the CURRENT sole BSR backend, not native or the rejected31ms assembler. Checklist:[ ] matched current control/mixed144/1200 graph kernel attribution [ ] actual live/candidate/cache/CSR counts per20outer [ ] quantify repeated block-contact scans versus physical contact count [ ] separate measured kernel time from inferred memory/instruction causes [ ] preserve q/pose bitwise against saved currentBSR trajectory. No production/math changes authorized by this question. Tooling under results/bsr-cost-20261013; reuse the mathematical-algorithm skill and existing performance record.

Diagnosis completed: all four sampled steps reproduce saved current BSR q/pose bitwise. Nsight spans control144/1200 6.221/10.390ms; mixed144/1200 22.748/33.547ms. Control dense: DAT2.801,refresh1.828,symbolic0.669,contact assembly1.717,other assembly1.245,burst1.088,other/gaps1.042ms.6,661–6,674live contacts produce533,084soft CSR incidences and5,488,277block-contact tests over20outers;21DAT filters inspect909,296retained rows and emit364,982VT/EE candidates. This is repeated adjacency scanning, not additional solver DOFs. Mixed geometry DAT-VT/response/persistence alone16.270ms; sparse mixed95–103contacts still spends16.141ms there. Empty-input isolated kernels take~8us each including event submission: the expensive active geometry, not empty block launch alone, explains the hundreds of microseconds per call. Current installed analytic response kernel fingerprint exactly equals source a05b47945e533ce7729a6af6912f93146128caf36637029c0078d26e498d2a24, whose capsule/triangle branch calls GJK. Native/analytic register counts DAT182/250,response75/221,persistence83/201. No measured DRAM-saturation claim. Prior no-GJK work was isolated and never adopted. Earlier statements implying current production was no-GJK were incorrect. Evidence under results/bsr-cost-20261013; no production code changed during diagnosis.

## Remove GJK from production, authorized2026-10-13
User: “删掉”, responding to discovery of the production GJK fallback. Checklist:[ ] delete GJK/simplex and unused iteration parameter [ ] adopt existing verified FP32 finite-feature distance inside original geometry consumers [ ] explicit unsupported pair failure [ ] independent geometry/scale/near-contact oracles [ ] rebuild affected installed artifacts and verify triangle fingerprints unchanged [ ] current BSR full control/mixed replay and matched-state timing. Contract primitive-geometry updated before implementation; direct experiment FP16/register caps are not adopted. Math remains the existing contact/Jacobian/DAT definitions. Backup results/remove-gjk-20261013/before. Performance7ms, BSR physical-history equivalence and other open tickets remain separate requirements.

Implementation: deleted support dispatcher used only by GJK, closest_simplex, gjk_pair_distance and unused iteration/vertex arguments; replaced distance with the previously verified FP32 fixed-feature code. Source tile_shape508→328lines; no new geometry owner/kernel/queue/state, no solver/contact/DAT policy change. The first copy used the experiment's preliminary direct_tail draft and failed TileLang parsing; replaced it with the actual verified fp32 source (explicit edge buffers and stable pre-subtraction normals); failure logs retained.366 FP64 constrained-reference cases pass, max scale-normalized distance error3.5859e-8m,normal-length error1.1921e-7,three unsupported pair classes rejected. Only five analytic artifact fingerprints changed;303other installed entries, including every triangle-only entry, are identical. Old five selected binaries moved out of installed artifacts to the backup evidence directory; no GJK production selector remains. Manifest has308entries.

Matched-start full-step test uses one unchanged BSR allocation, old/new captured graphs, restored identical state and10alternating measured replays each. Mixed14423.749→7.844ms; mixed120036.967→19.084ms. Old results match saved BSR at both frames; direct geometry changes post-step q by0.27034/0.08979mm respectively, so these are matched initial-state speedups, not identical inner trajectories.7ms remains unmet. Hardware counters were not collected; register/local-storage attributes are measured, not inferred DRAM throughput. Analytic response221→187registers,240→64local bytes; persistent dedup201→177,240→64; DAT-VT250→220,224→48. Fulltrajectory and world/reset checks are running.

Final validation: control1260 q/pose bitwise equal to pre-removal BSR at every frame. Far-capsule1260 soft q/all body poses bitwise equal to control; no inactive-primitive pollution. Mixed1260 finite with zero numerical diagnostics; maximum q difference from GJK trajectory0.140954m, so no trajectory-equivalence claim. Existing transport metric (grasp-patch rest diameter26.163mm, unchanged240-frame carry interval) passes both new mixed folds:12.281mm and9.307mm maximum hand-relative drift. Old mixed BSR second fold fails150.624mm; old/new control second fold both fail473.267mm. Thus BSR-ONLY-03 remains open for the ordinary scene; this deletion does not fix that pre-existing failure. New mixed own-trajectory event medians1447.499ms,120023.197ms; these states differ from matched-start measurements above.7ms remains unmet.

Capsule-pair side-contact8worlds30frames passes symmetry/nonpenetration, reset and graph replay. Installed library308entries passes compiler-free material/contact/plane/query/joint checks with zero compiler imports/subprocesses. Unsupported cylinder-pair whole-pipeline test explicitly fails through the existing invalid-geometry gate. Ruff check/format and gitdiff--check pass. New code changes only two production geometry Python files; no new pipeline stage or BSR change. First control harness repeatedly decompressed its reference NPZ; subsequent runs cache reference arrays on the host. All event timings exclude reference loading.

Deletion checklist:[x] GJK/simplex/unused arguments removed [x] FP32 direct distance in original consumers [x] unsupported pair failure [x]366 geometry oracles [x]5analytic artifacts replaced/303others unchanged [x]1260control/mixed/far replay [x]8world/reset/replay [x]matched-state timing. Separate requirements:[ ]7ms dense step [ ]ordinary BSR second-grasp failure.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| GJK-REMOVE-01 | P1 | Production still evaluated capsule/triangle through GJK despite no-GJK experiment | GJK and simplex code deleted; direct366-case oracle, compiled artifacts and full runtime checks above | Keep only supported direct distance; unsupported pairs fail explicitly | done | user: 删掉 |
| BSR-COST-01 | P1 | Repeated contact-list scanning and geometry/slot work keep dense steps above7ms | Control5.49million block-contact checks/step; mixed matched-start19.084ms after GJK deletion | Reduce repeated assembly/candidate/slot work without changing contact law or iteration budgets | open | |

## Correct grasp validation scope,2026-10-13
User challenges “BSR causes grasp failure; wasn't it fixed?”. Review confirms a validation mismatch: capsule-contact-fix/run.py and production examples/franka_fold.py replan second_fold at frame601 using actual frame600 q, and recompute gravity_efforts from current body pose each frame. Recent bsr-only/replay.py and remove-gjk/replay.py instead replay the old trajectory's saved joint_control verbatim, including old feedforward efforts, and never call second_fold. Their473mm patch drift establishes failure of that fixed-command replay, NOT failure of the repaired state-dependent production demo. Retract the prior unsupported conclusion that the ordinary production demo's second-grasp fix remains broken, and do not attribute failure to BSR storage. BSR-ONLY-03 needs a correctly planned production run; original native-to-BSR trajectory non-equivalence is still a separate observed fact. Checklist:[x] identify validation mismatch [ ] rerun unmodified production demo with current state-dependent planning and effort [ ] apply unchanged transport check [ ] correct final status. No algorithm/source changes. Evidence results/bsr-fold-recheck-20261013.

Correct production validation now complete: unmodified `examples/franka_fold.py --folds 2 --grid 41 --output results/bsr-fold-recheck-20261013`, current sole BSR+burst,20x5 RF,dt1/120, completes1260frames with no runtime error. Unchanged `tests/robot/check_fold_transport.py` passes both carries, maximum hand-relative drift12.482mm/16.003mm against26.163mm patch diameter, no premature release. Production's report intentionally leaves visual_review_pending true; no new visual certification is claimed. The prior fix is present and ordinary BSR production grasp passes this numerical transport check. Checklist all complete. Retract unqualified claims “ordinary BSR second grasp still fails” from the preceding GJK-removal report; they applied only to invalid-as-demo old-command replay. No physics, control law or planning source changed to obtain this pass. Historical bitwise trajectory differences and7ms performance remain distinct facts; neither proves a grasp failure.

## Current BSR sparse/dense timing and L2 counters,2026-10-13
User requests current BSR stage timing differences and L2 traffic, dense versus sparse. Read-only profiling, no production/contract/math changes. Checklist:[ ] use current successfully replanned production demo states [ ] sparse144/dense1200 stage timing [ ] actual per-outer contact/candidate/BSR work [ ] hardware L2 read/write/hit metrics and DRAM comparison [ ] distinguish timing traces from counter replay overhead/cache policy [ ] verify profiled states reproduce the accepted current demo. Reuse mathematical-algorithm skill; evidence results/bsr-l2-20261013. Do not reuse old-command replay as production grasp validation or old GJK timings as current primitive timings.

Current-state timing/work collection complete. Source is accepted `bsr-fold-recheck-20261013`, ordinary scene without capsule,1979 geometric points/1681 soft points/1701 BSR nodes. All1200 replay frames, sampled restored graph replays, and eager work-census steps match accepted q/pose bitwise. Identical20x5 RF and1226 graph kernel nodes per step. Three traced replays: sparse1446.2373ms, dense120015.2611ms; independent seven-sample event medians5.9063/16.2287ms (unlocked clocks; do not rescale stage sums to these different samples).

| Stage | Sparse ms | Dense ms | Increase ms | Sparse L2 MB, node counters | Dense L2 MB, node counters |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAT search/cache/filter/prediction |1.9336|3.3088|1.3752|100.524|559.627|
| Contact refresh/persistence/publication/CSR |0.5913|3.3849|2.7936|25.526|1171.776|
| BSR symbolic support |0.6932|0.8480|0.1548|83.709|286.222|
| Contact numeric assembly |0.3659|3.1171|2.7512|4.973|924.222|
| Other material/body/response assembly |0.9955|1.5956|0.6001|195.726|448.921|
| Burst solve |0.8187|1.8460|1.0273|97.208|235.077|
| Other state/joint/AL/fill/gaps |0.8391|1.1607|0.3217|63.255|319.866|
| Total |6.2373|15.2611|9.0238|570.921|3945.710|

Live contacts41–45→14717–14755; oriented actual BSR blocks16632–16636→40438–40502 (allocation capacity is not live work). Dense body contact CSR is zero, so these dense live contacts are cloth self-contact. DAT live cached rows455–481→126997–127032;21 filter rounds total9629→2667157 cached-row visits. Filtered VT/EE queues total4764→617440 pair-visits (dense79382VT+538058EE), not unique new BVH candidates. Per20outer soft CSR incidences1760→1178232; exact diagonal/upper-block-contact list checks14580→20704284. `live.cu:91` traverses the full vertex contact list for each output block; this count excludes its additional RHS scans. Contact refresh+numeric assembly account for61.4% of the measured9.02ms increase. Within refresh, response publication0.1792→1.3286ms, persistence0.0745→0.6529ms, CSR order0.0445→0.6047ms, CSR scatter0.0462→0.2945ms. BSR symbolic rebuilding alone is not the dominant time increase.

Actual Nsight Compute per-node counters collected in three strict application-replay passes, no cache flush/no clock manipulation, with both sampled frames bitwise accepted in every pass.2452 nodes matched to exact trace/capture order. L2 sectors are32bytes, MB decimal. Per-node sums: L2 read346.065→2620.083MB, write208.996→1224.235MB, other15.859→101.393MB; total570.921→3945.710MB. Weighted L2 hit rate73.19%→87.84%; contact assembler dense93.33%. DRAM read150.677→470.700MB and write93.103→322.032MB, total243.780→792.732MB. These establish heavily amplified L2 traffic but do not alone prove bandwidth saturation or exclude dependency/latency/compute costs. Whole-frame range counters are being collected to quantify per-node instrumentation/cache perturbation before adopting a production-frame aggregate.

Whole-frame counter validation completed using `--replay-mode app-range` (two passes, all sampled q/pose bitwise accepted), same uninterrupted graph and no cache flush. This is the authoritative aggregate for ordinary execution:

| Counter, per physical step | Sparse144 | Dense1200 | Difference |
| --- | ---: | ---: | ---: |
| L2 total MB |569.833|3943.260|3373.427|
| L2 read MB |348.551|2641.625|2293.074|
| L2 write MB |211.365|1206.582|995.217|
| L2 other-operation MB |9.917|95.054|85.137|
| L2 hit rate |95.23%|98.64%|+3.41 percentage points|
| DRAM read MB |18.702|66.040|47.339|
| DRAM write MB |7.754|90.482|82.728|
| DRAM total MB |26.456|156.523|130.067|

Per-node L2 totals differ from continuous whole-frame counters by only0.191% sparse/0.062% dense, supporting the stage-level L2 attribution above. **Per-node DRAM sums and hit rates are materially perturbed by profiling and must not be reported as ordinary-frame values.** Node-summed DRAM243.8/792.7MB is not the production-frame26.5/156.5MB. Whole-frame dense L2 hit98.64% supports repeated L2 traffic, not a claim of L2 capacity exhaustion. Measured contact refresh+numeric assembly explain61.4% of added time and61.2% of added node L2 traffic; burst adds1.027ms, symbolic support only0.155ms. Contact numeric assembly has20704284 repeated block-contact tests/step despite only14717–14755 live physical contacts perouter. This is a concrete algorithmic amplification. No peak-bandwidth/stall metrics were requested/collected, so neither L2 bandwidth saturation nor a purely memory-bound explanation is asserted.

Completed checklist:[x] accepted current production states [x]144/1200 timings [x] perouter work census [x] hardware L2 and DRAM [x] whole-frame cache-policy/instrumentation cross-check [x] every replay/measurement state bitwise accepted. Evidence `results/bsr-l2-20261013/{profile.py,analyze.py,summarize.py,counters.py,method.md,summary.json,control.*.nsys-rep,nodes.ncu-rep,ranges.ncu-rep}`; raw counters also exported as base-unit CSV. Only profiling artifacts and this evidence record changed in this request.7ms and BSR-COST-01 remain open; this is diagnosis completion, not a performance fix.

## Explain a traffic-preserving assembly improvement,2026-10-13
User asks how to change repeated traversal, noting the existing design was introduced to reduce traffic. Scope is review/proposal, no production authorization inferred. Checklist:[x] recover previous optimization rationale [x] distinguish scalar-to-block gather reuse from cross-block reuse [x] propose bounded change preserving single-writer/order/BSR reuse [x] state unmeasured tradeoffs.
Review: current `live_contact_finish` owns a complete3x3block perthread, so its nine coefficients share slot/ID reads and register accumulation; it writes the block once and burst reuses it. Earlier independent scalar coefficient ownership repeated these gathers percoefficient. The block-owner change preserves a real benefit; repeated perneighbor CSR scans remain a separate dimension. A previous eight-contact shared batch with expanded scalar/rigid coefficients and coefficient tiling regressed badly (historical31.075ms contact stage); do not present a return to that implementation as a fix.
Proposed first experiment only: retain current3x3output ownership, register accumulation, scalar arithmetic/order and one final numeric write. Within the existing pervertex contact kernel, cooperatively stage a bounded batch of compact contact records (IDs/weights/response parameters/normal tensor; no expanded perpair matrices) into shared memory, then consume records in the original CSR order across output owners. Keep uniform barriers for empty/partial batches and output tiles; use bounded scratch rather than assuming degree105 is a universal bound. This moves repeated output-owner metadata fetches from global/L2 to shared; it does not eliminate the output-block-by-contact matching count. Same source record may still be loaded by its different vertex owners and by another output tile for wide rows. No new global percontact matrix, float atomics, kernel stage, physical-contact pruning, or stale state reuse is proposed. Gains remain unmeasured; synchronization/shared bank conflicts/register use can regress performance. Check matrix/RHS/history/trajectory equality, current sparse/dense contact-stage time and actual L2, plus end-to-end step time before any adoption. If comparisons remain dominant after staging, compact block-to-contributor indices are a separate proposal whose construction/storage cost must be measured, not an assumed free improvement. BSR-COST-01 remains open.

## Correct the shared-staging benefit claim,2026-10-13
User challenges possible reuse: a contact only serves two vertices, so how much traffic can staging save? Read-only proposal audit. Checklist:[x] separate physical endpoints/mesh support from output-block owners [x] distinguish scalar logical checks from warp memory requests [x] quantify measured read/write envelope without inventing speedup.
A VT/EE pair has two geometric sides but up to four mesh-vertex support entries. More importantly, current64-thread pervertex owner traverses the same CSR position across output-owner lanes. Same-address loads by active lanes in a warp can already be coalesced/broadcast, and response/tensor loads in the soft branch occur only after a matching nonzero weight. Therefore20704284/1178232=17.57 logical block comparisons per incidence does NOT imply17.57 copies of physical L2 traffic or an available17.57x reduction. The prior staging proposal did not establish its incremental benefit over current warp coalescing. Shared staging may remove cross-warp/repeated-tile requests or improve sector utilization, but can introduce eager loads and barriers; savings can be zero or negative. Do not adopt it solely from the logical-loop count.
Measured dense assembler L2 read793.673MB,write130.172MB,other0.376MB. Only part of those reads is removable contact data; matrix reads remain necessary and current one-write-perblock policy remains. Eliminating ALL assembler reads (unattainable) would remove only20.1% of whole-frame L2; this is an absolute envelope, not an estimate. No defensible practical savings percentage is available without an isolated matched kernel measurement, including L1/L2 requests/sectors and timing. Preserve BSR-COST-01 as open and qualify the prior proposal accordingly. No production or experimental kernel changes in this review.

## Contact-producer preparation proposal,2026-10-13
User proposes preparing contact assembly during detection while data is local, removing pervertex contact assembly. Read-only design assessment. Checklist:[x] inspect actual detection/slot/response/BSR order [x] identify state and reduction constraints [x] distinguish compact preparation from expanded matrix traffic. No implementation authorized by this question.
Direction is reasonable: emit contact support/destination identities from the producer, compute each accepted live contact response at its existing state point, and let output-block owners reduce only their actual contributors rather than rescan all vertex incidences. Raw detection is too early for final numeric response: ResponseDedup.refresh retains prior slots, produces geometry and publishes deduplicated contacts; evaluate_slot_response depends on current trial Q, SlotState multipliers/stiffness and episode, and BSRBurst.initialize evaluates it before live_assemble. Current dynamic BSR block addresses only exist after live_rows/prefix/columns publication; earlier producers may emit vertex-pair keys, not assume final numeric addresses already exist. Producer local data are partly registers, not uniformly shared memory.
Multiple contacts and material terms contribute to the same BSR block/RHS, so direct overwrite is incorrect; removing pervertex scans still requires an ordered reduction per destination. Keep compact percontact coefficients and bounded integer contributor references, avoid globally materializing every3x3pair block merely to reduce it later. If topology/contributor preparation is moved earlier, preserve dedup/history/trial-state boundaries, unchanged contributor order and explicit symbolic coverage. Account for contributor-index construction and reduction traffic in complete-step timing; no savings or7ms outcome claimed. This supersedes treating shared staging alone as the preferred first remedy; BSR-COST-01 remains open.

## Contact-refresh overhead proposal,2026-10-13
User asks how to address the2.79ms increase and roughly46x L2 traffic in contact refresh/persistence/CSR. Scope: read-only breakdown and design proposal under no-additional-kernel/global-synchronization constraint. Checklist:[x] isolate refresh operations without mixing same-name AL finish calls [x] inspect scratch/publication/history path [x] identify residual CSR consumers [x] separate removable old costs from net unmeasured savings.
Dense refresh total3.384881ms/1171.776MB consists of response publication1.328631ms/598.262MB; previous-contact geometry0.652895ms/218.962MB; four CSR maintenance stages1.001848ms/~231.3MB; new-contact geometry0.236924ms/102.136MB; clear/retire/birth0.164584ms/~21.1MB. Respective sparse publication0.179229ms,persistence0.074463ms,CSR0.151054ms,geometry0.089343ms,clear/retire/birth0.097215ms. Do not use the operation-wide slot_stage counter279.410MB as refresh-only cost: it also includes outer-finish AL work; operation names alone are insufficient for this attribution.
Current persistent_contact knows Previous[row] slot but stages geometry plus kind/key into Raw/Geometry; publish_response re-reads staged geometry, follows response-equivalence hash chains, reconstructs IDs from topology, performs find_slot again, and publishes current geometry/history. Response dedup is physically required by current contract; old contacts can change closest feature and become equivalent, so bypassing dedup for old contacts is not justified. Proposal: carry known persistent-slot references through existing staging/publication, use one canonical staged geometry representation for dedup and publication, and organize temporary geometry for coalesced producer/consumer access rather than expanded pair matrices. Preserve old slot normal/state until its single accepted publication consumes them; retain exact dedup winner/history and current geometry updates. These reduce avoidable lookup/reconstruction/movement, but measured598MB also includes necessary publication/history work and cannot be counted entirely as removable.
Direct BSR contribution indexing could replace vertex-contact CSR degree/prefix/scatter/order maintenance within existing phase boundaries; the old1.002ms/231MB is replacement scope, not net savings. `reuse_refresh_scatter_program` also rebuilds slot identity hash, marks DAT vertices and clears IncPrevious, so deleting that entire stage without transferring necessary work is incorrect. Non-assembly CSR consumers include rigid-body force initialization (`tile_body_local.py`) and contact-area handling (`tile_contact_area.py`); these must consume equivalent direct contribution adjacency before the intermediate vertex CSR can disappear. Current global Control[3] birth/death flag drives broad CSR/hash work, including largely unchanged contacts. Keep stable contact identity/history storage and reduce topology-only work to changed support where feasible without new stages or stale geometry. BSR remains the same numeric format, and iteration budgets/contact laws remain unchanged. All proposed savings require whole-frame, ordered-state and L2 verification; no production edits or speedup claim.

## Direct contact-to-BSR and refresh implementation, authorized 2026-10-13
User: “那你就一起改吧”, accepting combined refresh/persistence/direct-BSR changes. Hard constraints: no added kernel/global synchronization stages, sole BSR+burst, preserve physics/history/dedup/contributor order, current 20x5 RF, no primitive special pipeline. Mathematical definitions unchanged. Evidence: `results/direct-contact-bsr-20261013`.

Checklist:
- [x] Preserve task-start production source/artifacts and same-session baseline.
- [x] Update contact-storage and BSR component contracts before implementation.
- [x] Compact staged geometry with support IDs and known persistent slot identity.
- [x] Publish BSR support directly in the existing refresh boundaries; route numeric contributors to BSR destinations in shared memory.
- [x] Preserve required physical corner adjacency and original RHS/body/area interfaces; remove unnecessary interface adapters.
- [x] Verify matrix/RHS/history, slot birth/death/reuse, rigid/analytic operator, area, failure gates and world/reset behavior.
- [x] Final accepted full production trajectory and mixed capsule replay.
- [x] Matched sparse/dense full-step/stage/L2 measurements.
- [x] Remove superseded task artifacts and finish source/manifest checks.
- [ ] Overall dense-frame target below 7 ms (still open).

Final implementation: canonical field-major physical-response scratch carries geometry, support IDs and known persistent slot through existing dedup/publication. Dedup winners and history updates remain unchanged. The existing four refresh boundaries now publish live-contact BSR support and the physical corner adjacency required by RHS/body/area. Snapshot old surviving corners before rank publication, preserve survivor order and merge sorted births. Reuse original packed corner offsets/indices and slot ordering workspace. The numeric kernel stages bounded raw contact inputs, routes corner contributions to shared-only BSR destination masks and reduces in original identity order. There is no global block-contributor table, scalar CSR matrix, CSR-to-BSR conversion, expanded contact matrix, floating atomic accumulation or extra synchronization stage. Remove the former `live_rows` traversal: graph nodes decrease 1226 to 1206 per step. Existing body/area/common assembly sources and original artifacts are unchanged relative to the task-start backup.

Rejected prototypes: the first linked-source prototype exposed same-epoch slot-reuse rank races at frame 89 outer 2; the frozen-survivor snapshot fixes the race and the synthetic regression covers old/new vertex reuse. Linked/contiguous global block-contributor storage passed functional comparisons but increased work/traffic. Its full app-range dense L2 was 4594.866304 MB versus baseline 3943.260 MB, DRAM 197.335680 MB versus 156.523 MB; same-session timing regressed 15.163949 to 16.690825 ms. Those counters are archived under `global-index-profile/` and do not describe final production. Global contributor arrays and source/interface adaptations were removed.

Final operator/history oracle: 40 snapshots (frames 144 and 1200, all 20 outer iterations) are bitwise equal to task-start production for row pointers, columns, transpose references, coefficients, inverse, RHS, RF history and identity-sorted contact keys/IDs/weights/data/state/episode. Contract tests cover 12 source epochs including births, deaths, same-slot reuse, repeated corner IDs, body support, clean reuse and empty retirement. Independent rigid/analytic J^TKJ, RHS and inertia oracles pass; contact-area conservation/order tests pass; BSR failure gates and 8-world eager/graph equality pass; dynamic soft/rigid and rigid/rigid collision replay passes. The area fixture needed a valid runtime packed header; operator fixtures now seed live slots before direct BSR support publication. Numeric acceptance thresholds were not weakened.

Final same-session Nsight medians: sparse 6.686336 to 6.285869 ms; dense 15.163949 to 12.524620 ms. CUDA-event medians: sparse 6.411968 to 5.947296 ms; dense 14.942976 to 12.570464 ms. Clocks were unlocked; timing alone is not a traffic or saturation proof. Final hardware counters and complete final replays are now recorded below. BSR-COST-01 and the 7 ms requirement remain open.

Final measured dense-frame breakdown (Nsight span medians from same-session baseline/final; L2 MB from independent strict node-counter passes, same accepted states):

| Stage | Before ms | Final ms | Before L2 MB | Final L2 MB |
| --- | ---: | ---: | ---: | ---: |
| DAT | 3.8979 | 3.2823 | 559.627 | 550.837 |
| contact_refresh | 3.3917 | 3.0019 | 1171.776 | 1293.154 |
| bsr_symbolic | 0.7719 | 0.4293 | 286.222 | 128.074 |
| contact_assembly | 3.0230 | 1.9953 | 924.222 | 991.555 |
| other_assembly | 1.2004 | 1.2601 | 448.921 | 447.097 |
| burst | 1.7254 | 1.4267 | 235.077 | 234.595 |
| other | 1.1536 | 1.1290 | 319.866 | 318.822 |

Whole-frame range counters: sparse L2 569.833→562.001 MB, DRAM 26.456→35.546 MB; dense L2 3943.260→3968.284 MB, DRAM 156.523→143.779 MB. Dense L2 has NOT improved (about +0.6%); sparse DRAM increased. Refresh L2 increased about 10.4%, numeric contact assembly about 7.3%, while BSR symbolic L2 decreased about 55.3%. Do not claim that shared staging removed redundant traffic, that this is proven bandwidth saturation, or that the 7 ms target is satisfied. Reduced comparisons/kernel work improves measured timing, but unchanged DAT/burst timing also varies with unlocked clocks, so the entire full-step difference is not causally attributable to edited kernels. Stage counters identify remaining cost: response publication 490.724 MB, direct support emission 338.007 MB, persistent geometry 156.655 MB, survivor snapshot/reset 105.115 MB and support order 75.075 MB. Final contact numeric L2 remains 991.555 MB. BSR-COST-01 remains open for total dense overhead/traffic.

Final-source validation completed: all 1260 accepted production frames match q/pose bitwise in every app-range/node replay pass. Mixed capsule and far-capsule 1260-frame replays also match prior no-GJK trajectories bitwise (zero q delta and zero diagnostics), and final 8-world capsule pair side-contact replay/reset passes. Final mixed event medians are 8.140/20.495 ms at frames 144/1200; far medians 6.584/10.288 ms. These different trajectories cannot be compared with the ordinary control frame as isolated capsule overhead. `operator-history.json`, test logs, `report.json`, `method.md`, traces and raw counters retain reproducible evidence. Targeted Ruff and git diff whitespace checks pass; 308 AOT and 14 native artifact entries have matching hashes. Unreferenced task-created AOT variants are archived; no superseded global contributor path remains in production.

Additional same-session mixed-scene baseline replay also passes all1260 frames: task-start event medians8.503/23.447ms versus final8.140/20.495ms at144/1200. The mixed case improves too but remains well above7ms; clocks remain unlocked.

## Why shared reuse did not lower L2, 2026-10-13
User asks why reuse did not reduce traffic. Read-only source/counter audit; no new production changes. Checklist: [x] compare actual read/write counters [x] distinguish warp broadcast from shared staging [x] identify new topology-maintenance traffic [x] avoid unsupported per-cause attribution.
Final dense contact assembler L2 reads rise 793.673→861.011 MB; writes remain 130.172→130.163 MB. Old owner lanes traverse the same corner index together, allowing same-address warp coalescing/broadcast; logical repetition is not independent physical requests. The new staging lanes gather different, identity-ordered slot IDs, eagerly loading all four weights, all five response fields and six tensor entries before destination filtering. Staging remains per vertex CTA and per 64-column tile, not one load per physical contact across all vertices. These source changes can offset reuse; the existing measurements establish the net increase but do not independently quantify cache/sector utilization or each source contribution. Shared-memory reads themselves are not L2 reads.
Dense refresh L2 rises 1171.776→1293.154 MB despite persistent geometry saving 62.307 MB and response publication saving 107.538 MB. New support reset/counts/emit/order total 519.380 MB; reset snapshots survivors to protect same-epoch slot reuse, and emit both scatters new corners and atomically builds BSR support/rebuilds the identity hash. Its 338.007 MB includes 123.193 MB of sectors outside the read/write categories; do not label all those sectors as BSR atomics without a dedicated breakdown. BSR symbolic L2 falls 286.222→128.074 MB, largely by removing live_rows (155.124 MB) and moving support work to refresh. Overall the traffic was partly shifted/replaced, not eliminated. The optimization reduces destination checks and measured time, but has not achieved the intended total-traffic reduction. BSR-COST-01 remains open.

## Remaining traffic reduction scope, 2026-10-13
User asks how traffic could decrease and doubts further reuse is possible. Read-only assessment; no kernel changes. Checklist: [x] separate required payload from L2 sectors [x] calculate dense payload [x] identify source-level transaction pattern [x] bound claims.
Dense census across20 outers:400528 soft upper BSR blocks imply14.419008MB of 9-float output payload;1178232 soft corner incidences imply89.545632MB of the19 staged ID/weight/response/tensor scalars (excludes wa/index/owner accesses, rigid geometry, output-tile repetition and other data). Actual whole contact kernel L2 reads861.011MB and writes130.163MB. These are not exact efficiency ratios: write counters also include diagonal/inverse/RHS writes and sources/metadata contribute reads. Still, mandatory bytes alone do not establish that the measured traffic is at its minimum.
Source-level output owners each store9 floats at block-major stride9; one scalar store instruction across owner lanes has36-byte spacing. A 4-byte access is accounted in32-byte L2 sectors; shared input lanes likewise gather nonconsecutive persistent slots. Proposed narrow experiment: preserve private3x3 accumulators and arithmetic order, transpose only final stores through existing CTA shared storage into contiguous cooperative writes, without a new kernel or global contribution table. Verify compiled store layout, traffic and end-to-end timing rather than assume compiler/cache behavior. Output savings are bounded by the current130MB write component and cannot alone resolve roughly4GB whole-frame traffic. Larger input savings would require better record/layout access, including its producer cost; simply adding more shared reuse is not an adequate proposal. No7ms promise or production authorization is inferred from this question.

## Incremental support and low-rank contact assessment, 2026-10-13
User proposes incremental construction/assembly and low-rank dimensional reduction. Scope: review existing snapshots/code, no production change. Checklist: [x] measure identity/support churn versus numerical changes [x] verify actual per-contact rank [x] distinguish factor storage from global dimension reduction [x] preserve no-new-stage constraints in proposals.
CPU-only comparison of final operator/history snapshots over19 adjacent outer transitions at frames144/1200 is saved in `results/direct-contact-bsr-20261013/incremental-scope.json`. Dense averages:14727.63 live contacts,15.89 births,16.37 deaths,14711.74 survivors; surviving IDs unchanged,14634.58 survivors change at least one weight bit (99.48%), all survivors change some contact-data field. Oriented BSR structure adds17.26/removes18.00 blocks per transition out of roughly40450 blocks. Sparse averages:42.05 live,0.42 births,0.53 deaths;39.84 survivor weight changes. Snapshot tests use exact bitwise differences, not claims of physically large changes. This supports incremental symbolic maintenance but does not justify freezing old geometry/numerical contributions. Subtract-old/add-new numerical updates can require nearly every contact and introduce history-dependent rounding; dirty-destination rebuilding must preserve contributions and ordering.
Actual frozen contact tangent in `tile_contact_slots.evaluate_slot_response` and the BSR assembler is Hc=Jc^T(alpha I+beta n n^T)Jc, with3-row relative-displacement Jacobian Jc. Rank is at most3; when alpha=0 it is at most1. Active friction commonly makes alpha positive, so no universal rank-one claim. A four-soft-vertex contact is a12x12 local operator of rank at most3; rigid Jacobians change local width but not this rank bound. Many contacts can sum to a full-rank global matrix; contact-coordinate dimension can exceed the5103 current generalized DOFs. Do not claim global dimensional reduction merely from individual contact rank.
Potential route: incrementally maintain contact support/BSR lookup destinations (birth/death/replacement-safe ownership), and retain small per-contact factors instead of expanded pair blocks. The latter requires consuming factorized contact action in the existing burst, with material BSR retained; it changes the pure assembled-BSR representation and needs whole-frame evaluation including repeated factor reads per inner iteration, diagonal/preconditioner updates, ordered reductions and synchronization. It must not resurrect the removed separate per-iteration contact-kernel pipeline. Algebraic equivalence does not imply bitwise identity after changing evaluation order. This is an assessment, not a production implementation or a7ms guarantee.

## Incremental support and factorized contact experiment, authorized 2026-10-13
User: “试试吧”, following the incremental-support / material-BSR plus factorized-contact proposal. Scope is an isolated experiment; production stays intact while validating. Apply mathematical-algorithm-development skill; experimental contract `docs/contracts/incremental-factor-contact-experiment.md`. No change to contact selection, geometry/history, RF20x5, precision or no-added-global-stage constraint. Evidence `results/incremental-factor-contact-20261013`.
Checklist: [x] preserve baseline package/artifacts [x] write separate experimental contract [x] incrementally update support with birth/death/reuse correctness [x] test factorized contact action inside existing burst [x] independent action/preconditioner/RF/rigid/analytic tests [ ] complete promotion trajectory/reset regression (not accepted; candidates rejected for performance) [ ] matched sparse/dense full-step timings and traffic [ ] document result and retain only validated improvements, leaving7ms target open unless measured.

User steering: “如果不行就只利用低秩特性加速gram计算”. Initial frozen dense comparison baseline12.526ms, incremental12.750ms, row-gather factors24.491ms. Contact-coordinate curvature variant (no added grid sync) improves over row-gather but still baseline12.939ms versus14.252ms in a second matched frozen run. Do not promote either factorized solve. Gram-only experiment now keeps original full BSR/topology/burst and stages the six K entries once per corner for reuse in existing Gram calculations. Separate experimental contract updated before implementation.

User correction: the objective is lower traffic, not fewer arithmetic operations; load J once and handle its four vertex outputs. Gram-only completed1260 ordinary frames bitwise, but that alone proves neither traffic nor efficiency. Stop treating arithmetic reduction as the target. Next isolated experiment shares compact inputs across four vertex owners while preserving exact output reduction order. Cross-group/tile reuse is incomplete; measure rather than claim4x. Direct arbitrary contact scatter would need conflicting-write reduction and cannot preserve the current deterministic order using unordered floating atomics.

Experimental outcomes to date (all under `results/incremental-factor-contact-20261013`, no production adoption):

- Incremental support: exact support refcounts handle births/deaths/reused slots; survivor IDs are saved only for births. Clean-symbolic reuse still checks capacity. Twelve lifecycle epochs and1260 accepted ordinary frames pass bitwise. Matched dense timing12.939→13.171ms fails the performance gate; extra support-count state is not adopted.
- Per-row factor action: independent ordinary/analytic RF-on/off operator/preconditioner/RHS/reference-solve checks pass, but matched dense12.526→24.491ms. Removing repeated BSR coefficients shifts cost to repeated contact-direction gathers. Rejected.
- Per-contact curvature in existing burst reductions: no extra grid barrier or launch. Independent ordinary/analytic RF-on/off oracle passes; missing non-contact diagonal for contact-free material rows in the initial prototype was repaired before validation. Matched dense12.939→14.252ms, despite oriented blocks40452→16560. Rejected. Both factor trajectories remain finite across1260frames but differ from the baseline (maximum soft-position differences0.0992m and0.0586m respectively); algebraic agreement is not physical trajectory acceptance.
- Gram-only staging:1260 ordinary frames match accepted q/pose bitwise. This reduces repeated arithmetic but has not demonstrated reduced traffic, and is superseded as the optimization objective by the user's traffic correction. It is not promoted.
- Four-vertex shared-input experiment: same full BSR, one owner per output, same identity order, no new global buffer/kernel/barrier. Shared integer hashing deduplicates records inside each four-row tile; sources spanning tiles/groups still repeat. Ordinary/analytic RF-on/off explicit matrix differences are exactly zero, reference solve relative errors at most1.65e-7. Matched restored full frames144/1200 are bitwise accepted,14724 contacts and40452 blocks on dense output. Unprofiled dense event median12.398→13.030ms, sparse6.468→6.237ms; unlocked clocks and only7samples limit timing certainty. Full1260 autonomous group replay has not been run and no production-readiness claim follows from frozen checks. Compiled contact CTA changes64→256threads,56→64registers,5936→28848Bshared; neither spills. Whole-frame hardware traffic pending.

The task-start source audit reports zero production source changes. Rejected experimental packages remain reproducible evidence only, not a production selector/fallback. BSR-COST-01 and7ms remain open. Testing is complete for the stated negative comparisons, not for production promotion; unperformed full mixed/reset/world scenario gates are not marked passed.

Four-row hardware comparison completed: whole-frame dense L2 total3985.064→3796.820MB (-4.72%), reads2643.824→2457.834MB, writes1129.087→1126.843MB; DRAM138.986→142.268MB. Sparse L2 total562.930→561.889MB; DRAM31.822→37.647MB. Two app-range passes preserve every numerical check. Do not claim a4x traffic reduction or lower total execution cost: ordinary event dense time regresses12.398→13.030ms, and DRAM increases. Last dense outer logical compact-record loads58896→51506 (-12.55%); cross-group/tile duplication remains. Evidence `group-ranges.ncu-rep`, `group-ranges.csv`, `group-traffic.json`, `frozen-group-events.json`, `group-method.md`. NCU-instrumented timings in later `frozen-group.json` are excluded. Reject this grouping candidate; production unchanged.

User challenges the earlier claim that contact assembly already became contact-centric. Corrected audit: only support emission/response evaluation are contact-centric. Production `burst/bsr/live.cu:53-60` selects one active vertex perblock and its corner span; lines70-74 load the slot's full inputs again in each vertex CTA. Shared routing is within that vertex, not across all four supported vertices. Thus the requested contact-centric numerical assembly is still NOT implemented. Prior wording conflated direct contact-to-BSR symbolic publication with numerical assembly and overstated completion. The four-row prototype also does not fulfill globally one load percontact. Keep this discrepancy open; do not reinterpret the user requirement as satisfied by partial reuse.

User explicitly requests actually changing contact numerical ownership (“那你就改不就得了？”). Implement one-contact producer covering every supported soft row, followed by conflict-free identity-ordered reduction within the existing final-publication kernel. No extra launch. Reducer consumes precomputed contributions, not original J/geometry/response. Keep the candidate isolated until actual traffic, timing and physical acceptance; do not call the prior four-row grouping this implementation. The product-store rounding and global private-contribution cost are explicit experimental risks.

Contact-owned numerical experiment results (same evidence root; production remains unchanged):

1. `producer`: onewarp percontact loads support/weights/response/normal/Jacobian, emits every supported soft row's Gram/RHS contribution in a bounded512B record. Existing final-publication kernel performs identity-ordered BSR reduction; graph remains1206nodes. No unordered float atomics. Fully expanded products introduce separate rounding: independent operator differences about3.66e-9 relative, but one dense step differs by0.000830m soft /0.000845 pose components and live count changes14724→14658. Dense11.862→17.384ms. Rejected; these are not comparable identical-output workload costs.
2. `compact`: replace expanded soft products by c=w_a*sum(w_b) and six K entries; preserve original RHS multiply-add. Producer also publishes BSR destinations. Rigid18-coefficient values keep original inner sum. Reducer reads destination/coefficient records, not original contact IDs/weights/response/normal/rigid-point arrays. An initial numeric-record bound83floats was too small for two soft/two distinct rigid supports; its explicit overflow gate fired in the synthetic oracle. Correct bound88, allocation91, record480B. Corrected ordinary/analytic RF-on/off matrices equal baseline exactly. Same physical frozen dense output14724contacts/40452blocks, but11.760→17.473ms. Nsight compact dense source production4.381ms, reduction/publication3.058ms versus baseline contact finish1.890ms +publish0.035ms (medians of3graph replays), all1206nodes. Rejected scheduling.
3. `compact_fast`: parallel pair destination lookup/prefix within each warp, retaining exact expressions/order. Oracle passes exactly, full1260 ordinary frames bitwise. Same-input dense11.784→14.937ms. Further implementation `compact_final` skips rigid-only work for soft-only contacts, packs per-corner spans and destination entries, stages integer routes in bounded shared memory. Oracle passes exactly; full1260 ordinary frames bitwise. Same-input dense11.812→13.639ms, sparse5.835→6.315ms (unlocked clocks,7samples). No promotion.
4. `compact_lookup`: existing BSR-column publication additionally writes a validated direct destination lookup; reducer reuses dead shared route storage for coalesced completed-block stores. No extra kernel or numeric expression change. Ordinary/analytic RF-on/off oracle and restored frames144/1200 bitwise. Dense11.999→14.021ms, sparse5.699→5.852ms. Still regresses; no full autonomous mixed/world validation or traffic claim for this rejected follow-up.

Authoritative whole-frame hardware comparison for `compact_final` (app-range, two passes, all sampled states bitwise accepted, no clock forcing/cache flush):

| Frame / counter | Baseline | Contact-owned compact |
| --- | ---: | ---: |
| sparse L2 total MB |587.532|578.556|
| sparse DRAM total MB |27.238|45.392|
| dense L2 total MB |4001.213|3999.390|
| dense L2 read MB |2656.683|2559.217|
| dense L2 write MB |1132.354|1228.006|
| dense DRAM total MB |172.320|305.544|

Dense read reduction97.466MB is almost exactly canceled by write growth95.652MB; total L2 reduction0.046% is not meaningful progress. DRAM worsens. Single contact-input production does not eliminate global intermediate handoff traffic. Timing plus counters reject this candidate under the user's efficiency objective. Evidence `compact-final-ranges.{ncu-rep,csv}`, `compact-final-traffic.json`, `frozen-compact-final-events.json`, `compact_final/{verify.json,factor-oracle.json}`, `compact-trace.2.{nsys-rep,sqlite}`. Counter-instrumented event numbers in the non-events JSON are not ordinary latency.

Scope precision: these producers cover soft BSR rows and their soft/rigid columns; original rigid-only/body preparation remains unchanged. Thus even a successful soft assembler cannot be described as one J load across the entire solver/physics pipeline. There is still a destination-owned reduction, which consumes compact prepared coefficients; it is not the old vertex-owned geometric/J evaluation. The implementation has no additional launch, but transferring current values through a global record defeats the intended total-traffic improvement. Direct final BSR overwrite would be incorrect where contacts share destinations; unordered floating atomic scatter is not a tested or adopted shortcut. The unresolved problem is efficient overlapping-output reduction without this handoff cost. Production integration and the7ms target remain unfinished; no rejected path is installed as a fallback.

## Contact assembly, maintenance and low-rank PCG implementation, 2026-10-13
User authorizes: (0) ensure contact assembly acceleration is integrated; (1) optimize refresh, persistence and index maintenance, explicitly evaluate CUB warp sorting; (2) exploit low rank to accelerate PCG. Production adoption is authorized after correctness and performance gates; previous rejected experiments are not accepted implementations.
Checklist in requested order:
- [x] 0. Measure a concrete numeric assembly improvement, verify and integrate it (shared K reuse; globally contact-owned single-load assembly remains unresolved).
- [x] 1. Evaluate CUB birth sorting and reduce redundant support publication; verify lifecycle/order and same-state timing/traffic before integration.
- [ ] 2. Reassess the rejected factor-action bottleneck, implement a distinct low-rank PCG improvement and measure operator/solve/full-step costs. Do not label Gram-only assembly a PCG improvement.
Read component contracts contact-storage, resident-burst-experiment, local-only-pcg, local-pcg-residual-forwarding, vocabulary and runtime/RF mathematics. Evidence continues in results/incremental-factor-contact-20261013. Preserve no-added-global-stage, complete contacts, original geometry/history and configured RF budget. Target7ms and BSR-COST-01 remain open.

Isolated candidates measured (unlocked clocks; use same-session controls, not cross-run absolute numbers): CUB32 birth-run sorting passes exact order/lifecycle but has no steady-state speedup; even skipping0/1 births gives dense order0.253ms vs0.248ms in node trace. Warp-per-contact support emission passes same-frame checks but increases emission0.418→1.129ms; rejected. Per-thread word-mask support combination is modestly faster in repeated comparisons (11.567→11.408ms full dense). Gram-only trace confirms contact numeric1.898→1.796ms while unchanged burst1.425→1.423ms; complete1260-frame bitwise replay already established. Coalesced final stores and64-byte raw-geometry packing did not show whole-step benefit; neither is selected. Packing requires complete alternate-producer lifecycle work before any possible promotion and is not in production.

Birth-free survivor publication candidate passes12 source lifecycle epochs and restored sparse/dense physical equality. Candidate final combines original BSR/burst with shared K reuse, per-thread support-word combining and direct birth-free survivor publication. No CUB production dependency is added when its measurements do not justify it.

Low-rank follow-ups: cooperative warp gather changes reduced-factor dense12.193→12.026ms, still slower than same-run assembled BSR11.659ms. Direct support publication variant12.366ms and30KB shared factor cache12.398ms versus11.679ms control also fail the whole-step gate. Four ordinary/analytic RF-on/off checks for warp gather pass: relative operator≤9.892e-9, reference-solve≤1.195e-7. Restored dense steps retain14724 contacts but soft positions differ≈3.9e-5m, so these are algebraically matched approximations with different floating evaluation, not bitwise trajectory acceptance. More validation/traffic pending; no factor path is promoted merely for fewer BSR blocks.

### Production selection and verification
The selected change modifies exactly two runtime CUDA sources relative to the preserved baseline: `burst/bsr/live.cu` (shared six-entry K reuse) and `burst/bsr/contact_index.cuh` (combine target-word integer writes; directly publish birth-free survivor spans). Component contracts were updated before production source installation. Source check now explicitly covers unchanged rows inside dirty epochs, retirement-only nonempty rows and complete retirement. No new kernel, array, launch, global barrier, precision change, backend or runtime selector. Graph remains1206 nodes. Numeric CTA retains56registers/no spills; shared memory5936→5424B. Support emission uses42registers and a32B lane-private indexed local array; ptxas reports zero register spills, which does not mean zero local-memory traffic.

Candidate1260-frame ordinary, mixed-capsule and far-capsule replays all match the accepted previous physical states bitwise. Forty independently captured operators/history snapshots (all20outers at144/1200) match every recorded matrix/RHS/preconditioner/reference/history/key/geometry/state/episode field exactly. Ordinary/analytic RF-off/on synthetic matrices match baseline exactly and reference-solve relative errors≤1.645e-7. Twelve source epochs pass all four ordered-publication transition classes. BSR fixed-row/failure/capacity gates and8-world eager/capture checks pass. Contact-area partition/conservation/once-only response ordering pass. Capsule side-pair8-world60-frame reset/replay passes. The first combined test runner accidentally retained the no-runtime-compiler test's import blocker across independent tests; fixed the harness to run separate processes, and all tests then passed. This was not a production failure.

Same-state21-sample alternating CUDA events: sparse5.825536→5.807104ms; dense11.621024→11.366400ms (-2.19%). Frequent unlocked-clock outliers limit small absolute latency claims. Final Nsight dense affected-kernel medians (three restored replay graphs each): contact numeric1.903895→1.797624ms; support emit0.423241→0.298949ms; source order0.249578→0.212387ms; unchanged burst1.422964→1.422901ms. Whole traced dense span13.260381→11.446051ms is NOT claimed as the optimization benefit: untouched DAT/response stages also fluctuate. Use repeated same-state events plus affected-kernel attribution, not this inflated total difference. All graphs retain1206 nodes. Sparse traced spans5.872627→5.840339ms.

Whole-step app-range counters (two replay passes, cache-control none, clock-control none):

|case / metric|baseline|selected BSR|low-rank warp candidate|
|---|---:|---:|---:|
|sparse L2 MB|587.044|581.074|538.574|
|sparse DRAM MB|26.398|43.641|45.362|
|dense L2 MB|3992.429|3868.778|4512.919|
|dense L2 read MB|2655.712|2546.943|3389.039|
|dense L2 write MB|1124.671|1123.127|1028.748|
|dense DRAM MB|177.431|175.305|161.233|

Selected dense L2 falls3.10%, with near-flat DRAM. Sparse L2 falls1.02% but DRAM increases; do not claim uniform memory-level improvement. The selected path adds no global storage and passes the complete identical-output checks. Lower L2 is measured, not inferred from arithmetic reuse. Low-rank contact coordinates increase dense L2 by13.04%: less assembled matrix storage does not compensate for repeated input/action gathering. Its burst stage is2.231138ms versus original1.422964ms (+56.80%); it remains rejected even though its sparse numbers are close. Different floating evaluation/temporary contact traversal means no deterministic physical trajectory acceptance is claimed for that experimental variant.

Evidence: `final-traffic.json`, `final-ranges.{ncu-rep,csv}`, `final-stage.json`, `final-trace.{1,2}.{nsys-rep,sqlite}`, `frozen-accepted.json`, `accepted/{verify,history-comparison,bsr,primitive-reset,mixed-replay,far-replay}.json`, oracle/regression logs. Nsight completed all graphs and physical assertions; its final optional JSON write initially failed because the earlier sudo counter run owned that same generated JSON. Restored ownership of those two task-generated profiler files, and recovered event results from the complete log into `final-trace-events.json`; no GPU result was lost or fabricated.

Task status: numeric assembly and maintenance improvements are selected for production, including explicit CUB measurement and rejection. Low-rank PCG acceleration is NOT achieved; existing BSR/burst stays unchanged. The earlier globally single-load/contact numerical-ownership request also remains unresolved; shared K reuse is not that implementation. No geometric relinearization or history law was removed. BSR-COST-01 and dense<7ms remain open. Final production artifact rebuild/source verification is recorded below when complete.

Final production verification completed: installed and rebuilt only ordinary/analytic live_assemble; production source audit lists exactly the two CUDA files above. A fresh production1260-frame replay is bitwise equal to the accepted ordinary trajectory; ordinary/analytic RF-on/off explicit matrices/RHS/reference solves and all12source epochs with explicit transition coverage pass again. The emitted source differs from the fully tested candidate only in comments/whitespace (token equality checked). All308AOT and14native artifact hashes match their manifests. Targeted Ruff and git diff whitespace checks pass. Shared K reuse and support/order maintenance are now active defaults; no low-rank PCG or CUB sorting path was installed. The third requested acceleration outcome remains open, as do globally contact-owned numerical assembly and7ms.

### User correction: cooperative assembly, full refresh, compact coefficients

2026-10-13: User specifies (0) cooperative synchronization is allowed for contact-owned assembly and necessary result stores are not grounds for rejecting it; (1) accelerate the full refresh rather than pursuing incremental maintenance; (2) represent J^T K J with fewer stored coefficients and expand when consumed, without enlarging storage through extra contact-direction/result arrays.

Requested outcomes, in order:
- [ ] 0. Contact-owned assembly reusing one loaded contact across its destinations, with cooperative synchronization and explicit ownership/reduction for overlapping destinations; measure full traffic and time.
- [ ] 1. Accelerate full refresh, persistence and index maintenance. The previously accepted local changes remain active, but do not establish completion of this broader outcome.
- [ ] 2. Compact coefficient storage consumed directly by the existing PCG action; remove the need for a simultaneously stored expanded contact matrix or new global Jp/KJp/force intermediates. Include metadata and repeated reads in the measured cost.

Readback confirms production live_contact_finish is still vertex-owned, while LIVE_BSR in burst.cu still reads nine floats per referenced block. No implementation or new benchmark for the corrected design is claimed in this clarification. Cooperative grid synchronization establishes visibility and phase ordering but does not itself reduce conflicting stores or expose CTA-private shared memory to other CTAs. For a four-soft-support contact, the exact local block formula is H_ij = w_i w_j K, allowing four weights and six independent symmetric K coefficients plus routing metadata; this count is per contact, not a claim that a sum of contacts or rigid Jacobians has the same representation. Existing full-system contact physics, RF and preconditioner requirements remain in force. Relevant contracts remain contact-storage, resident-burst-experiment, local-only-pcg, local-pcg-residual-forwarding and the separate experimental design; none is changed to imply that the rejected intermediate-vector pipeline satisfies this request.

User authorizes implementation: “优化”. Preserve a fresh baseline including the two accepted prior changes under results/compact-cooperative-contact-20261013. The ordered checklist above remains open. First examine exact compact contact-only block storage and on-chip reuse across burst iterations, with no global direction/action intermediates. A symmetric aggregate contact block needs six independent entries even when individual terms have low rank; material and rigid blocks retain nine. This is a compact aggregate representation, not the per-contact four-weight factor layout, and must be reported precisely. Cooperative full-publication scheduling is a separate comparison; no physics, contact membership or solver budgets may change. Actual source ownership remains an explicit acceptance item.

User asks why there are14,724 contacts for roughly2,000 points. Do not equate live primitive records with actual force-bearing contacts. A new exact baseline replay observes every initialize at frame1200, with the original20x5/dt and full trajectory bitwise checks. This specific benchmark has1681 soft vertices and1701 solver nodes. At outer20:4825 VT +9899 EE =14724 unique identities; all four supports are soft. EE reverse duplicates are absent. Only88 records have a nonzero current ContactResponse force (211 participating vertices). The other14636 have exactly zero current force but nonzero normal curvature. There are9104 records within the1mm detection distance, of which9016 are force-free; another5620 are outside detection, kept by episode history, all force-free and decaying. Physical contact thickness is0.5mm. Saved earlier snapshots contain91 nonzero history multipliers, which must not be confused with the88 current responses. Thus the dense workload is dominated by proximity/retained zero-force normal blocks, not fourteen thousand simultaneously force-bearing contacts. Whole frame counts vary slightly across the20outers. Evidence: results/compact-cooperative-contact-20261013/contact-census.json and contact-census-last.npz; every physical frame matches the baseline bitwise.

The enabling production rules are contact-storage's2026-10-04 episode retention and zero-force normal-curvature provisions; tile_contact_persistence.py keeps rows when inside detection or episode>=0.01, and evaluate_slot_response in tile_contact_slots.py assigns episode*k normal curvature even with zero projected force. This census does not by itself authorize deleting those terms under an unchanged-operator performance claim. Keep the excessive live workload concern open and report it separately from coefficient/index optimizations.

### Production data-flow readback requested by user (2026-10-13)

- [x] Draw the current Franka BSR + burst computation/data flow from production source; distinguish contact incidence from BSR row indexing, global storage from local reuse, and installed code from isolated experiments. Explanation only; no production change.

Source readback: dual_state_local_pcg.py:194-279 schedules retained DAT, refresh, local assembly/solve and trial/history/anchor updates. contact_refresh is initialized to None in this owner. retained_dat/owner.py:262 refreshes physical geometry from the retained candidate queue, matches historical slots, then retires/births records. ContactSlots binds SlotIds/SlotWeights/ContactData and the five-entry ContactResponse separately. burst/live.py:411 invokes four support kernels; bsr/contact_index.cuh publishes vertex contact_offsets/contact_sources and BSR bits/degrees. These are distinct indices. bsr/live.cu:188 constructs rowptr/columns/refs, material destinations/factors/blocks, then live_contact_finish, live_body and live_publish. Material assembly starts the numeric system; contact assembly reads ordered vertex incidence plus slot IDs/weights, response and geometric K data. Its outer destination tile loop can reload the vertex's contact list when degree+1 exceeds64. Shared K6 reuse is limited to that CTA/tile; distinct vertex CTAs still reload a common contact. Body preparation/body assembly also consume contact data. bsr/burst.cu LIVE_BSR reads assembled global blocks and metadata for RF/PCG actions; it does not read raw contact slots. The cooperative refresh, compact int2/float2 coefficients and burst matrix-cache experiments under results/compact-cooperative-contact-20261013 are not the installed production flow.

The diagram is a stage/data dependency view, not a claim that each box is one kernel or that independent branches execute concurrently. Ground/plane contact and material/inertia/joint contributions enter the assembled system separately from mesh/analytic contact slots. Original optimization checklist remains open.

### User accepts vertex-owned assembly and compressed BSR (2026-10-13)

User now permits retaining vertex output ownership if L2 traffic is reduced, and explicitly authorizes compressed BSR for PCG rather than moving per-contact factor assembly into every action. This supersedes globally contact-owned numeric production as a required implementation mechanism; lower traffic and full-step efficiency remain the objectives.
- [x] Reduce assembly L2 traffic while retaining independent vertex output ownership and the original ordered numerical sums. Verified by the selected fixed-record producer/consumer comparison and complete replay checks below.
- [x] Accelerate PCG through compressed assembled BSR and coefficient reuse; include symbolic construction, encoding, metadata, decoding and occupancy in end-to-end cost. Selected direct refs decoder and bounded cache validated below; no extra global index table.

Readback of the earlier four-vertex experiment: logical loads58896 to51506 (-12.55%), whole-frame dense L2 -4.72%, dense event12.398 to13.030ms. Its integer shared hashing, local barriers and increased resources are added implementation costs; individual causal latency shares were not isolated. New CPU-only census on the saved frame1200 outer20 computes unlimited intra-group lifetime-reuse bounds for consecutive ID groups:4vertices50852loads (-13.658%),8vertices49548 (-15.872%),16vertices48810 (-17.125%),32vertices48422 (-17.784%). These are contact record load counts, not hardware traffic/speedup predictions. Evidence results/compact-cooperative-contact-20261013/vertex-group-load-bound.json. Enlarging consecutive-ID groups alone offers limited additional reuse. Proposals requiring future measured validation: improve slot gather transaction utilization with compact/vector-friendly contact inputs and cooperative loads without changing output ownership; choose reuse groups by actual shared contacts only if grouping cost is recovered. No new production code or performance claim in this explanation.

2026-10-13 user says “做”: implement fixed/coalesced contact reads without runtime dedup or added synchronization, and compressed BSR with existing indices only. Candidate path: fixed80B slot-addressed contact inputs produced at the existing column boundary, plus compressed BSR cleanup/direct numeric initialization. Measure input-only, compression-only and combined independently; unchanged physical/solver state and full production baseline remain controls. Extra record production traffic is included. No production adoption yet.

### Selected layout validation and measured cost (2026-10-13)

The first combined candidate lowers dense whole L2 from3862.618 to3221.632MB but costs0.387ms extra symbolic/record preparation, while numerical contact assembly saves only0.137ms. Four-lane branch/shuffle scheduling is rejected as the final consumer. The rowpack variant keeps fixed80B slot-addressed inputs but lets each original loader use aligned int4/float4 reads directly. It retains the existing barriers and ordered sums. The selected package is accepted, with unused ABI pointer positions renamed contact_inputs/slot_rows, dead variable-prefix metadata removed, a reference-address bound, and setup-time cache reduction on resource limits. No additional pointer position or index allocation was added.

Same restored frames,20x5RF,dt1/120,15alternating trials (discard4), unlocked clocks: rowpack sparse5.709088→5.567168ms, dense12.086688→10.905472ms. Nsight node traces keep1206kernel nodes per full frame for all variants. Dense symbolic including input packing0.491807→0.671784ms, contact numeric1.850884→1.479665ms, sum2.342691→2.151448ms; burst1.428006→1.120688ms. Sparse symbolic0.3784→0.4882ms, numeric0.2986→0.3238ms and burst0.8093→0.6349ms; do not claim every sparse stage improves. Exact source values are in rowpack-stage.json, event samples in frozen-rowpack.json.

Final rowpack app-range counters include every producer/consumer and all20outers. Dense L2 total3858.861280→3222.890752MB (-16.48%), L2 reads2532.247232→1920.832352MB (-24.14%), writes1127.834176→1103.713120MB; DRAM154.098176→169.231616MB increases9.82%. Sparse L2 total584.299456→504.953216MB, DRAM32.665984→34.175744MB. These are decimal MB and counter runs do not supply ordinary latency. Claim lower L2 and measured end-to-end improvement, not universal cache-level improvement. Inputs occupy80*contact_capacity additional bytes; the allocated coefficient buffer shrinks for the Franka fixture, but no universal allocation saving is claimed for every topology.

The combined3 version passed exact ordinary/analytic RF-on/off matrices, zero/partial/full cache equivalence,1260-frame ordinary/mixed/far reference trajectories,12source epochs and full BSR/body/area/8world capsule reset regressions. Final accepted loader reruns these checks before production installation. The original dense<7ms objective remains open. This accepts vertex-owned assembly under the latest user direction, not globally contact-owned scatter. Evidence under results/compact-cooperative-contact-20261013/.

Final accepted package passes ordinary/analytic RF-on/off explicit matrices exactly, zero/partial/full cache equivalence,1260-frame ordinary/mixed/far bitwise trajectories,12source lifecycle epochs, BSR failure/multiworld graphs, body operator/contact area and8world capsule reset/replay. Installed exactly five source files: burst/live.py, burst/live_plan.py, burst/common/assemble.cuh, burst/bsr/live.cu, burst/bsr/burst.cu. Pointer names replace two unused ABI fields in place; no struct growth. Updated the production matrix test decoder and added direct cache/index alias checks. Rebuilt live_assemble, live_assemble_analytic and live_burst. Fresh production1260-frame ordinary replay and all four matrix/cache oracles pass. Production source is byte-identical to accepted; all14native and308AOT manifest hashes verify. Source audit and production proof are in the production/ subdirectory. A last same-session baseline/installed-production timing comparison is recorded separately because unlocked GPU clocks materially vary between sessions. The7ms objective stays open.

Installed-production matched timing: frame144: baseline5.675776ms to production5.514240ms; frame1200: baseline12.739424ms to production12.009472ms. All sampled positions/poses and the1200-frame control prefix remain exactly equal. Across the two same-state comparisons, dense gain is about5.7–9.8%; absolute milliseconds vary with unlocked clocks. Use the last installed comparison, not the fastest isolated replay, for final reporting. Evidence frozen-production.json/log.

The final production BSR test also passes explicit column/reference alias and absent-value_offsets assertions, cached/direct frozen solves for cache sizes0/1/full, RF on/off, fixed rows, overflow/nonfinite latching and8world pure-rigid eager/capture equality. Targeted Ruff and git diff --check pass. No other production source changed relative to the fresh baseline.

### Reduce contact input packing cost (2026-10-13)

User requests “把打包成本降低”. Current accepted production is the baseline, including compressed BSR/cache and the80B contact input view.
- [x] Lower measured record-publication cost and verify full-frame effect against that baseline on identical sparse/dense states.
- [x] Preserve exact operator/trajectory, existing indices, kernel count, synchronization boundaries and physics.
Inspect resident-burst-experiment and the separate incremental-factor-contact-experiment contract. First compare removing unused padding writes and dividing a record among fixed lane groups in the existing column kernel. No consumer changes. Record-stage timing includes column publication; do not label the whole symbolic phase as pure packing time. Old precompression baselines are not the control for this request.

Producer-only experiments (current production as control): omitting padding writes gives no meaningful live_columns change (~20.45us); separate per-field stores with4/8lanes are slower (~22.59/21.12us). SASS confirms these are separate predicated stores and thus do not coalesce the disjoint fields. Joining the fields at one STG.E.128 improves the8-lane version to~17.63–17.66us versus20.45–20.50us for dense per-invocation medians. Columns execute20times per step: this is only about0.057ms of typical kernel time saved, not a millisecond-scale whole-step claim. Registers40→36, unchanged688B shared/one existing barrier, no spills. Disjoint pack CTAs in the same launch worsen dense cost (~24–31us), rejected. A64B+4B split consumer view slightly worsens downstream assembly; reject it in favor of unchanged80B consumer format. No experiment has been installed in production yet.

Whole-step hardware counters, production versus8-lane common-store candidate: dense L2 total3217.378→3193.558MB, read1917.577→1914.765MB, write1101.450→1080.382MB, DRAM160.760→158.697MB. Sparse L2 total499.467→492.534MB. Exact frozen physical states and1200-frame prefix pass all candidates. Desktop GPU interruptions create occasional hundreds-of-microsecond kernel outliers and considerable full-step timing variation; preserve raw samples, do not infer whole-frame gain from different-session medians. Evidence pack*-trace, frozen-pack*.json and pack-traffic.json.

User asks whether incremental packing is possible, then clarifies the immediate question is why packing and assembly are separate. Explained that packing is an introduced consumer-layout conversion, not an independent physical requirement. It occupies the existing column kernel but still adds a complete contact pass and intermediate traffic. Assembly maps weighted K terms to final BSR outputs. Eliminating the conversion would require final response producers to emit the consumer layout directly, including contact-area scaling and synthetic/bypassed response paths. Do not assume geometry publication already contains final force/K. The user clarification does not establish that this producer integration has been implemented or validated.

### Direct publication by final response producers (2026-10-13)

User authorizes “做” after the proposal to remove the intermediate packing pass.
- [x] Final response evaluation emits the existing80B assembly input record directly; area-enabled contacts emit it after area scaling.
- [x] Delete the column-kernel packing traversal, preserving vertex-owned BSR assembly, direct existing slot addressing and kernel boundaries.
- [x] Verify exact ordinary/analytic operators, full baseline/mixed/far trajectories, area/reset/multiworld behavior, and matched sparse/dense time/traffic including producer cost.
Existing production baseline is pack-before/vertex_lab; no producer-only experiments were adopted. Canonical response remains required by rigid and other consumers. The only active production refresh has contact_refresh=None and evaluates slot_response in initialize. Synthetic tests that bypass evaluation must seed both representations as a producer, without adding a runtime fallback or hidden conversion kernel. No physical law or numerical budget changes are authorized.

Direct upstream publication implemented and installed in six production files: contact_slots.py owns the existing80B view and binds it; contact_area.py passes that view to final area publication; tile_contact_slots.py publishes it from local final response values; tile_contact_area.py publishes it after exact response scaling; burst/live.py aliases slot-owned storage without a duplicate snapshot key; burst/bsr/live.cu deletes the packing traversal. Existing native ABI pointer positions remain unchanged. No extra kernel, index, synchronization, physical law, solver budget or changed contribution order. The original canonical response is still needed by rigid/other consumers; this change removes the conversion pass, not every additional record store.

The scalar-write first implementation is rejected: dense response18.0→40.8us, while column publication20.5→7.9us. Writing the same local record through five explicit float4 stores lowers response to28.16us, recovering a small net gain in these two stages. A four-float temporary variant raises registers72→80 and gives no measured latency benefit; rejected. Selected vector response uses72registers,0barriers,0stack/spills in an offline resource compilation; production executes the AOT artifact. Dense per-outer median sums from upstream-vector-stage.json: response+columns0.778100→0.722294ms. Raw mean sums and desktop-interrupted outliers remain recorded; do not attribute outliers to the changed algorithm. Numeric assembly is unchanged.

Selected whole-step counters: dense L2 total3202.401888→3135.187264MB (-2.10%), reads1905.341568→1838.605632MB, writes1098.780960→1098.249472MB. DRAM149.099776→155.235712MB increases4.12%; there is no universal memory-level gain. Sparse L2 total504.118368→503.743424MB; DRAM37.441792→31.322624MB. Source reads decrease but necessary record stores remain. Kernel count stays1206per step. Earlier matched event medians show no reliable whole-frame gain; do not promote a stage-time improvement to a claimed overall speedup. The original7ms objective remains open.

Full verification on freshly built production passes: ordinary/mixed/far1260-frame trajectories exactly match prior baselines, ordinary/analytic RF-on/off operator and cache oracles,12source lifecycle epochs, BSR failure/multiworld graph checks, rigid operator, area scaling/publication/inactive-slot checks, and8world capsule reset/replay. A128-case8world direct response/Schur oracle checks the newly published IDs/weights/force/K against canonical final response, including friction branches. Synthetic producers explicitly seed both views in test helpers; no runtime repacking fallback is introduced. Direct response diagnostics now pass BodyPose/ContactInputs and use the current64-field header. Rebuilt4affected AOT entries (including the shared-macro resident diagnostic) and2native assembly entries; all308AOT and14native manifest hashes verify. Targeted Ruff and git diff --check pass. Source matches the validated selected package exactly; evidence upstream-production/source-audit.json.

The preceding incremental census is retained as diagnostic evidence: over19within-frame transitions, retained identities keep IDs unchanged,99.48% change weights,98.15% change K,22.05% change force, and100% change at least one consumed field. This supports removing the conversion pass rather than skipping whole-record updates for unchanged membership. No incremental packing path was installed.

Final installed-production comparison uses101alternating restored trials, discarding20, with unchanged RF20x5/dt and exact position/pose assertions. Sparse medians5.505760→5.500928ms; dense11.169632→11.197440ms. Dense median paired difference is-0.036897ms with an exploratory paired bootstrap95% interval[-0.084991,+0.037152]ms, so no clear whole-frame speedup is established. The median-of-each-series result is slightly slower, and is retained rather than selecting the favorable statistic. These unlocked, shared-desktop measurements verify the cost limitation; the implemented improvement is elimination of the redundant packing pass plus the measured~0.056ms response/column-stage saving and lower L2 reads, not completion of the7ms performance goal. Evidence frozen-upstream-production.json and upstream-production/timing-summary.json.

### Retain producer integration and compare sparse/dense detail (2026-10-13)

User requests “保留这个优化，然后给我列一个稀疏密集细节耗时对比”.
- [x] Keep the installed direct response publication and removed packing traversal unchanged.
- [x] Measure current sparse144/dense1200 stage costs under the same RF20x5, dt1/120 and restored states; report workload and traffic alongside time.
Use the existing contact-storage and resident-burst-experiment contracts; this request authorizes evidence collection only. Current matched unprofiled event medians remain5.500928/11.197440ms. Collect11 graph traces per frame to limit contamination from shared-desktop outliers; keep raw data and distinguish summed per-node median kernel durations from full-frame CUDA-event measurements.

Current production source remains byte-identical to the validated selected package for all six affected files. New11-replay Nsight captures per frame retain1206kernel nodes and pass exact state/pose/diagnostic assertions. The full1200-frame control prefix also passes. No production source or contract changed in this reporting task.

| 阶段 | 稀疏144 (ms) | 密集1200 (ms) | 增量 (ms) |
| --- | ---: | ---: | ---: |
| DAT 搜索、筛选、预测几何 | 1.836 | 3.118 | +1.282 |
| 旧接触几何刷新 | 0.073 | 0.216 | +0.143 |
| 新接触几何计算 | 0.089 | 0.250 | +0.161 |
| 接触筛选结果发布、匹配槽位 | 0.118 | 0.952 | +0.834 |
| 槽位与历史状态更新 | 0.144 | 0.494 | +0.350 |
| 接触支撑索引维护 | 0.311 | 0.792 | +0.480 |
| 接触力/K 计算及直接写出 | 0.049 | 0.564 | +0.515 |
| BSR 行列与引用生成 | 0.396 | 0.418 | +0.022 |
| 接触数值装配 | 0.322 | 1.482 | +1.160 |
| 材料计算与装配 | 0.498 | 0.466 | -0.033 |
| 刚体计算与装配 | 0.404 | 0.311 | -0.094 |
| PCG burst | 0.629 | 1.069 | +0.441 |
| 其余状态、关节、平面和结果发布 | 0.698 | 0.702 | +0.004 |
| Kernel 合计 | 5.569 | 10.835 | +5.266 |

Each row sums medians at individual graph-node positions across11replays. These are kernel durations, not an additive partition of the earlier unprofiled CUDA-event medians5.500928/11.197440ms; profiler/session clock and scheduling conditions differ. Raw per-node/group/operation sums and replay spans are retained, including interrupted outliers. Do not normalize the table to the event numbers.

Within DAT, query0.574129/0.841141ms, prediction geometry0.411815/0.797590ms; grouped filtering0.055778/0.459466ms. Within BSR symbolic, live_columns0.151039/0.157439ms; it no longer traverses contacts for packing. Thus column publication is no longer a significant sparse/dense delta. Source-based explanation: larger search/filter queues and retained contact lists enlarge geometry/publication/index work; vertex-owned numerical assembly consumes more incidences and destination blocks; burst traverses a larger BSR graph. Per-stage time alone does not prove memory stalls rather than compute/atomic contention.

Workload at last outer: both1681soft vertices/1701solver nodes; live records41/14724; offdiagonal directed BSR references16632/40452. Dense88records carry nonzero current force, while14636force-free records have nonzero normal curvature, so live records must not be called actual force-bearing contacts or broadphase candidate counts. Earlier selected-version whole-step NCU captures give sparse/dense L2total503.743424/3135.187264MB, L2reads297.117120/1838.605632MB, L2writes194.800320/1098.249472MB, DRAM31.322624/155.235712MB. These are separate counter runs, not per-stage counters. Traffic includes other L2 transaction categories beyond reads+writes. The dense<7ms objective remains open.

Evidence: results/compact-cooperative-contact-20261013/current-detail.{1,2}.{nsys-rep,sqlite}, current-detail-stages.json, current-detail-table.json, current-detail-events.json, profile-current-detail.py, analyze-current-detail.py, plus frozen-upstream-production.json, upstream-traffic.json and contact-census.json.

### Review remaining contact/DAT optimization options (2026-10-13)

User asks how to optimize the contact-count-dependent intermediate stages while deprioritizing further numeric-assembly work.
- [x] Inspect actual publication, slot/history, support-index, response and DAT data dependencies; distinguish already-installed shortcuts from new proposals.
- [x] Give prioritized source-backed optimization proposals and state their limits. No implementation or contract change is authorized by this discussion.

Findings: tile_contact_geometry.publish_response traverses Heads/Raw bucket chains per candidate, loading ordered_support for preceding matching hashes. Worst-case bucket work can be quadratic, but actual bucket lengths/comparison counts are not yet measured; do not assert this accounts for all0.952ms. Known-slot publication already bypasses find_slot, physical geometry already skips previously live keys, and contact_dirty already suppresses unchanged-topology index reconstruction. group_filter_program already shares primary primitive points per16-entry page and warp-aggregates output reservation. These are not new opportunities.

Proposals, in priority order: (1) measure bucket occupancy/comparison load, then test cooperative bucket comparison with existing Heads/Raw traversal and exact original winner rules, without claiming a new global sort is free; (2) integrate response evaluation into final slot geometry/state publication for survivors and births, explicitly supplying the correct trial positions/body poses while retaining anchor-defined geometry, area-scaling ownership, necessary canonical stores and all birth/retire boundaries; feasibility/resource limits require an experiment, this is not implemented; (3) test consuming same-state DAT filtered pairs directly in geometry computation before discarding loaded coordinates, while retaining the queue required by later accepted-anchor physical refresh and preserving all acceptance/conservative-radius rules; no reuse across anchor/trial states; (4) improve full index reconstruction via locality/vectorization and aggregation within existing ownership, not another claim that unchanged-membership skipping is new. Canonical/history and consumer records have distinct live consumers, so fusion cannot eliminate all stores. The nearly universal changed numeric fields in the earlier census rule out unchanged-membership-based skipping of numeric refresh.

Contact count reduction by deleting zero-force rows is outside unchanged-operator optimization because these rows retain normal stiffness. The existing7ms objective remains unproven; no speedup estimate is presented as measurement. Source inspection and proposals do not establish that contact numeric assembly has reached a hardware limit.

### Implement contact intermediate-stage optimizations (2026-10-13)

User authorizes “做” for the preceding prioritized proposals. Preserve the installed upstream publication and compressed BSR/burst as the fresh baseline under results/contact-middle-20261013/baseline.
- [ ] Measure response hash-bucket lengths and repeated comparison traffic; test cooperative comparison while preserving exact representative rules.
- [ ] Test integrating survivor/birth geometry publication with response evaluation using explicit immutable trial inputs; retain necessary canonical data and area ownership.
- [ ] Test same-state DAT filtering/geometry handoff, retaining candidate coverage and accepted-anchor relinearization.
- [ ] Evaluate full support-index maintenance within existing boundaries; do not reintroduce already-installed unchanged-membership shortcuts as new optimizations.
- [ ] Adopt only measured improvements with operator/history/trajectory/reset oracles and matched sparse/dense timings, traffic and updated contracts.
Applicable contracts: contact-storage, resident-burst-experiment, dual-state-local-pcg, dual-state-dat-acceptance and runtime-search; math: dual-state-dat, contact-area and the existing contact response definition. No contact pruning, solver-budget or force-law change. Rejected variants stay outside production.

### Fuse contact intermediate publication (2026-10-13, resumed authorization)

User explicitly requests reuse of the established assembly synchronization approach and fusion. DAT/BVH is excluded. Preserve current production as results/contact-fused-20261013/baseline.
- [ ] Fuse survivor/birth history publication with frozen response and direct BSR support using local contact data; no standalone response traversal.
- [ ] Fuse remaining support index phases with cooperative grid synchronization, preserving retirement, old-source snapshot, prefix, birth scatter and deterministic order dependencies.
- [ ] Verify operator, source order, area, history, analytic/ordinary, graph/reset and full Franka trajectories before adoption.
- [ ] Compare matched sparse/dense full frames and stage costs; retain only verified improvements. No physics, candidate, budget or DAT changes.
Prior isolated results are under contact-middle-20261013: local response fusion passed ordinary/mixed/far1260-frame oracles and regressions; other bucket/DAT/atomic experiments were rejected. The last unlocked-clock whole-frame run was noisy (dense medians14.999/15.035ms); the earlier matched stage saving of approximately0.314ms does not establish an equivalent saving in that noisy run.

User correction: fusion is for reduced traffic and improved reuse; extra synchronization/traffic is rejected. The direct-adjacency plus cooperative variants under candidate/warp/fast/limit are rejected and never installed. They recomputed support in unchanged epochs and did not materially lower topology time. Fast variant passed full ordinary/mixed/far trajectories and all operator/source/area/reset checks, but matched profiler dense totals13.744→13.567ms and sparse7.030→7.252ms did not justify adoption. Proceed with only producer-local response reuse; restore the original support lifecycle. Support-index fusion remains unresolved. Further improve the accepted prototype by passing the newly rotated local history and analytic local point metadata without reloading their canonical stores. No extra index/sync/buffer.

Accepted local-data reuse was installed and verified: reuse-events.json gives
sparse7.227856→7.229440ms and dense15.124800→14.559232ms (31 alternating frozen-state
replays, first5 discarded, unlocked clocks). reuse-traffic.json gives dense L2
read1846.827→1565.822MB, write1102.749→1100.715MB and total3147.931→2864.714MB.
Sparse total501.668→502.695MB is not a reduction. Both installed production library
and publication checks pass; isolated ordinary/mixed/far1260-frame bitwise oracles,
operator/source/area/reset checks pass. Support fusion and dense<7ms remain open.

User challenges unchanged writes: "按理来说写入应该减少了...中间量原地复用了".
Audit: soft assembly already reads80B packed inputs; rigid assembly still reads
five response channels and expands tangent from canonical geometry. Hence fused
producer kept duplicate response stores. Canonical geometry/history also have
endpoint-AL, next-epoch and diagnostic consumers and cannot simply be discarded.
- [x] Route rigid BSR force/tangent consumers to the existing packed record.
- [x] Eliminate duplicate five-channel response publication for area-disabled
  dual-state BSR; retain area/native scratch lifetimes.
- [x] Verify operator and full trajectories and measure writes and elapsed time;
  adopt only without added synchronization/storage or altered equations.

The first write-removal candidate passes all three1260-frame bitwise trajectories,
area/publication with poisoned unused response, operator/source/reset checks.
NCU write-traffic.json: dense L2write1103.702→1057.900MB (-4.15%); total2861.055→2807.019MB.
Sparse write194.804→195.116MB is essentially unchanged and not a claimed saving.
The dense20B/record logical store removal is amplified by scattered field-major
sector accesses. Following consumer unification, also omit the six redundant
normal-product stores in area-disabled fused BSR and verify again.


Final duplicate-write removal installed (2026-10-13): area-disabled fused BSR no
longer stores5response or6normal-product floats (44logical bytes/live record/outer).
Rigid force/tangent uses the existing80B packed view; original normal, weights,
physical prior, AL history and analytic point data remain available. Area/native
scratch lifetimes remain unchanged. No new buffer/index/traversal/synchronization.
Four additional implementation files changed relative to accepted local reuse:
tile_contact_slots.py, tile_body_local.py, burst/common/assemble.cuh and
burst/bsr/assemble.cu. Synthetic body oracle now seeds packed inputs before body
initialization. Publication oracle poisons omitted channels, supplies reconstructed
normal products only to the independent old-library oracle, and poisons them again
before actual assembly; final packed results remain bitwise equal.

All final writes/publication.log, regressions.log, verify.log, mixed.log and far.log
pass; three1260-frame physical trajectories are bitwise unchanged. Ordinary and
analytic area on/off,12source epochs, operator/RF/failure checks,8-world capsule
replay/reset pass. Separate analytic body-operator oracle passed for the unified
consumer change. Final installed library/publication smoke checks also pass.

write-final-traffic.json (NCU app-range, complete frame, no forced cache flush or
clock locking; variants run in separate processes from identical frozen144/1200
states and each replay checked against full-trajectory golden):

| Frame | Metric MB | Before duplicate-store removal | Final |
| --- | --- | ---: | ---: |
|144|L2 read|296.609184|291.232544|
|144|L2 write|194.852960|194.790752|
|144|L2 total|503.255488|497.811968|
|144|DRAM|37.311360|31.698304|
|1200|L2 read|1563.358144|1541.952384|
|1200|L2 write|1103.844256|999.037632|
|1200|L2 total|2865.468928|2739.199488|
|1200|DRAM|159.016576|137.790080|

Dense L2 writes drop104.806624MB (9.49%); L2total drops126.269440MB (4.41%).
Sparse store change is tiny; sparse reads/DRAM vary with cache/environment and are
not attributed to elimination of this small contact workload. Scattered field-major
slot stores explain why sector traffic saved exceeds logical44-byte payload.

write-abba.json uses four sequential processes in reuse/writes/writes/reuse order,
31frozen replays per frame per process (discard5). Sparse run medians before
7.524352/7.577088ms, after7.303632/7.825888ms; dense before14.060544/14.666752ms,
after14.291376/14.241280ms. Pooled medians7.567360→7.483904ms and
14.499840→14.291376ms are descriptive only; inter-run variability prevents a
confident elapsed-time speedup claim.7ms target and support-index fusion remain
open. Adoption is supported by verified store/traffic reduction and unchanged
physical/operator output, not a claim of substantial frame-time reduction.

The earlier write-measure.py mixed-library swapping harness failed its golden
check and its numbers were discarded. The final independent-process harness
uses each variant's complete real production setup and passes every frozen output
check; no failed mixed-harness measurement is included above.

### Explain remaining fusion limits (2026-10-13)

User asks whether the unfinished parts are impossible and for objective reasons.
This is an explanation/audit request; no additional production changes in this turn.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| fusion-limit-1 | medium | No impossibility result exists for further reuse/fusion; failed cooperative prototypes only demonstrate failure of their specific schedule. | Rejected candidate/warp/fast/limit rebuilt adjacency in clean epochs and retained snapshot/scatter/order traffic; current contact_index.cuh still dirty-gates all four phases. | Preserve reuse gates and evaluate eliminated transfers, not launch count. | open | |
| fusion-limit-2 | medium | Remaining cross-record dependencies constrain order, not necessarily kernel separation. | tile_contact_geometry.publish_response compares other raw records; retained_dat.owner.refresh retires before birth; contact_support_reset freezes old spans, counts computes offsets, emit scatters births, order merges per-vertex sources. | Retain required completion boundaries while minimizing payload carried across them. | open | |

Necessary dependencies: exact current representative selection must account for
competing candidates before committing a survivor; slots must not be reused while
old ownership/history is still being read; compact destination offsets require
completed corner counts; per-vertex ordered output combines multiple contacts.
These prevent treating the entire operation as independent contact-local work.
They do not prove that complete contact records need repeated global transfers,
that every current kernel is necessary, or that no reuse improvement is possible.
No measured register-capacity argument establishing impossibility was obtained.

### Payload and computation of the three remaining dependencies (2026-10-13)

User asks whether deduplication, slot recycling and support-index publication
necessarily need large traffic, and what their computation is. Source-only byte
estimates use the existing dense census (about19016 raw/14724 live at a sampled
outer,1979 geometry vertices,1701 solver nodes); these are NOT stage L2 counters.
Ordinary raw record:15geometry floats +4raw integers =76B,1.445216MB population.
One full comparison checks4IDs,4weights,12weighted-normal components and distance,
plus identity ordering; hash/identity rejects avoid most full comparisons. Existing
buckets.json reports about51k chain-visit upper bound and13k full-comparison upper
bound at late dense outers; these are bounds, not measured executed comparisons.
Slot retirement reads Previous/Seen (about8B/live,0.117792MB at14724); death/birth
adds free-list atomics and small integer/state initialization. Do not charge the
already-fused force/history geometry work to slot allocation itself.
Support:4corner codes/contact =0.235584MB; one1979-element count vector is7.916KB;
1701x54uint32 adjacency words =0.367416MB. Their sizes are distinct from traffic:
current reset snapshots old corners, emission scatters births/builds adjacency,
order compacts/merges survivors and sorts new corners using repeated code/key
reads and temporary writes. Unchanged membership skips reconstruction.
The small payloads do not imply bandwidth saturation. Dependent scattered reads,
repeated passes, noncoalesced sectors and atomic contention can dominate despite
little floating arithmetic.20outers multiply work; no new per-stage hardware
counter attribution has been measured in this explanation.

### Proposed ownership and reuse design (2026-10-13)

User asks how to design the remaining work. This section is a proposal, not an
implemented result or a modification to the production contract.
- [x] Describe producer/consumer ownership, actual transfers to remove, preserved
  completion boundaries and implementation risks without promising a speedup.

1. Keep the existing candidate scratch required by cross-contact comparisons.
   Assign competing bucket records to a cooperative tile so the compared IDs,
   weights, weighted normals and distance can be reused on chip. Empty/singleton
   buckets need no pair comparison; long buckets require bounded tiling with all
   original earlier-identity comparisons, including candidates rejected by some
   other candidate (equivalence is not assumed transitive). No global floating
   record sort or new candidate payload array. Bucket population is mostly small;
   do not turn every singleton into a full costly CTA. Exact lane scheduling and
   resource/performance acceptance still require measurement.
2. Keep current fused survivor publication. For newborns, pass only raw-candidate
   and output-row identities across the existing retire-before-birth boundary,
   using the existing integer row/birth storage. Birth consumes Geometry/Raw
   directly instead of write_new_contact materializing another full record in
   packed I/F followed by publish_slot rereading it. Preserve VT corner mapping,
   analytic metadata, history initialization and capacity/overflow semantics.
3. On retirement, invalidate the retiring contact's old corner entries via its
   still-valid old ranks before slot reuse; dead-slot ownership uniquely owns
   those integer stores. Old survivors remain readable without snapshotting every
   old source. Use existing source and old_sources allocations as alternating
   input/output tables, and existing corner_work for birth ordering. Keep old
   offset bounds (small per-vertex metadata), prefix current counts, sort new
   corner IDs and merge with the valid old ordered sources into the other table.
   All consumers must read the selected table consistently; select/swap on device
   at the existing completion boundary for graph replay. This requires explicit
   source-view plumbing for native body, area and BSR consumers, not an extra
   per-contact lookup table. Preserve clean-membership reuse, full identity order,
   birth/retirement in the same slot and empty-first-epoch handling. Support bits
   still rebuild only on real membership changes; do not pre-emit every epoch.

Expected removals are candidate-record duplication for births and full old-source
snapshot copying; bucket-local reuse targets repeated comparison loads. Required
cross-contact selection and count/offset ordering remain, using existing phase
boundaries. Do not claim that all accepted candidates fit resident registers or
that every source traversal can disappear. Validate each change separately with
poisoned-unused-buffer checks where applicable, exact support/order/history,
area/native/analytic cases, graph/reset and full trajectories, then stage and
whole-frame sector counters and timing. No speedup magnitude is established yet.

### Implement the proposed reuse design (2026-10-13)

User explicitly authorizes "做" for the preceding design, in order2→3→1.
- [x] Remove newborn contact payload duplication; hand off only existing candidate/output IDs.
- [x] Invalidate retired corners locally and alternate existing source buffers; remove full old-source snapshots/copy-back, preserve graph-safe consumer selection and clean reuse.
- [x] Implement and evaluate bucket-local comparison reuse with bounded long-bucket handling and unchanged winner rule.
- [x] Validate each step and adopt verified traffic improvements, with full ordinary/analytic trajectories, area/native/operator/order/reset/capacity checks and sparse/dense counters/timing.
Fresh baseline: results/contact-reuse-design-20261013/baseline. Applicable owners:
contact-storage, resident-burst-experiment, dual-state-local-pcg; unchanged math.
No contact pruning, solver budget or DAT/BVH changes; no new global boundaries
or per-contact index tables. Rejected experiments are not production fallbacks.


### Reuse implementation and measured adoption (2026-10-13)

Implemented all three prototypes separately; production adopts birth candidate
handoff and alternating integer source tables only. The bucket-sharing prototype
is rejected, not a production fallback. No new global phase, per-contact index
allocation, changed contact selection, DAT/BVH algorithm, PCG budget or physics.

Birth carries `-2-candidate` in the existing pending row until slot allocation,
then uses the original Geometry scratch and exact VT corner permutation. It omits
the temporary packed payload; native VBD still uses its existing publisher.
Retirement replaces its existing launch and invalidates dead corner entries before
slot reuse. Existing `contact_sources` and `old_sources` alternate; only old span
bounds remain snapshotted. The selector is a spare order-offset integer and is
included in reset/capture. Rigid assembly, area and native BSR use the selected
view; clean membership skips the same support reconstruction as before.

A validation failure exposed that RetainedDAT copied a contact manager and replaced
its retirement binding with the old kernel. Keeping the BSR retirement binding
fixed the old-corner invalidation defect; exact publication/source tests and full
trajectories subsequently passed. The synthetic operator fixture now declares an
empty previous source span before its first artificial contact publication, rather
than presenting unretired synthetic corners as existing persistent contacts.

Traffic: Nsight Compute app-range replay, cache/clock control disabled, saved exact
frame144 (sparse) and1200 (dense), same20x5 budget, each variant in a separate
process. Units are MB (sectors x32 /1e6); measurements include the whole frame,
including unchanged DAT/BVH. Raw reports: traffic.ncu-rep and traffic-repeat.ncu-rep
under results/contact-reuse-design-20261013.

| variant | sparse total L2 run1 / run2 | dense total L2 run1 / run2 |
| --- | ---: | ---: |
| baseline |504.092 /505.597|2743.330 /2745.213|
| birth only |509.379 /506.646|2749.467 /2742.482|
| birth + index (adopted) |499.130 /497.190|2678.557 /2664.433|
| index only |— /499.582|— /2660.107|
| bucket sharing on top |511.836 /—|2777.799 /—|

Adopted dense total traffic drops2.36% and2.94%; sparse drops0.98% and1.67%.
Birth's small whole-frame effect is not established by these noisy totals. A
separate eager profile of publication + retirement + birth across the20 dense
outers measures563.744→553.486MB total L2 (-1.82%), reads259.084→249.912MB,
writes269.150→268.125MB. stage-traffic.ncu-rep contains the40 ranges; both eager
outputs still exactly match the frozen-frame golden. Birth removes real stage
traffic but does not establish a standalone frame-time improvement.

Separate-process timing sequence baseline/birth/index/bucket/bucket/index/birth/
baseline,31 graph replays per frame with5 discarded; all replays check exact q,
body poses and diagnostics. Median results (ms):

| variant | sparse two runs | dense two runs |
| --- | ---: | ---: |
| baseline |7.345 /7.289|13.829 /13.864|
| birth only |7.253 /7.104|13.486 /13.967|
| birth + index |7.306 /7.369|13.872 /13.508|
| bucket sharing |7.745 /7.656|16.738 /16.859|

No robust whole-frame speedup or7ms target achievement is claimed. Bucket sharing
is clearly slower. It removes some repeated rival loads, but bucket traversal
scatters lanes previously loading adjacent candidate rows and eagerly loads full
rival geometry before cheap hash/identity rejection. The prototype's serialized
bucket traversal and lower useful lane occupancy add overhead. These are specific
implementation limits, not an impossibility result for all on-chip reuse designs.

All three prototypes pass response/publication/order/area/operator/reset checks
and all three1260-frame ordinary/mixed/far trajectories bitwise. Bucket also passes
97 injected candidates per bucket with a nontransitive distance chain, exercising
more than32 entries without truncation. Scripts, builds and logs are retained in
results/contact-reuse-design-20261013; rejected source stays there only.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| reuse-bucket-1 | medium | Shared-bucket prototype increases whole-frame traffic and dense time. | traffic.json; time-3/4-bucket.json; exact long-bucket and full trajectory tests pass. | Keep existing production comparison schedule; any future sharing must retain coalesced candidate loading and avoid eager full rival loads. | open | y |

Production final verification is recorded below after artifact rebuild and tests.

Final production verification: validate-production.log passes all10 groups,
including ordinary/mixed/far1260-frame bitwise trajectories,8-world60-frame capsule
capture/reset, response/area and ordinary/analytic rigid operators, exact source
ordering, RF on/off operator checks and overflow/nonfinite rejection. Source test
now poisons the inactive source table each epoch, checks selector toggles only on
membership changes, and verifies clean epochs leave the inactive table untouched.
Rebuilt312 AOT entries and6 affected native Assembly artifacts; all14 native
manifest hashes verify. check_precompiled_library.py passes with312 native AOT
entries, zero compiler imports and zero subprocesses. Ruff and git diff --check
pass. installed-files.txt lists the17 code/test files affected by this adoption.
The bucket-sharing optimization remains open as reuse-bucket-1; this is not a
claim that every proposed reuse optimization or the7ms target is completed.


### Cost and value of bucket comparison optimization (2026-10-13)

User asks “这块占多少时间 值么”. Read-only performance attribution; no production
algorithm change. [x] Measure current sparse/dense publication cost and distinguish
pure comparison from the fused stage; [x] judge benefit without assigning the
whole stage to bucket filtering.

Current production graph replay: RF20x5, frozen frames144/1200,11 restored traces
per frame, nsys --cuda-graph-trace=node. All frozen positions/poses equal golden;
1186 kernel nodes per frame. Operation mapping uses the existing validated
assignment with the20 standalone response calls removed and the native retire /
fused publication / birth names updated; every native name and node count checked.
Evidence: results/contact-reuse-design-20261013/current-stage-times.json,
timing-stages.py, analyze-current-stages.py and current-stages.{1,2}.nsys-rep.

Sum of per-node medians: sparse kernel total7.449ms, fused response publication
0.1614ms (20 calls); dense kernel total13.005ms, fused publication1.2040ms (20 calls,
9.26% of kernel time, approximately60.2us per outer). These include candidate
comparison, slot matching, survivor geometry/history and fused response publication.
They are NOT a pure bucket-comparison measurement. Birth is separately0.0517 /
0.1242ms. The whole fused publication stage is therefore an upper bound for time
that eliminating pure comparisons could save; shared/candidate traffic changes
may also affect other stages and cannot be predicted from that bound alone.

Judgment: this stage merits small measured improvements, but the already slower
shared-bucket rewrite is not worth adopting/continuing as-is. A hypothetical2x
speedup of the entire dense fused stage saves only0.602ms (~4.6% of measured kernel
time); a2x speedup confined to comparison saves less. This cannot close the current
whole-frame gap to7ms by itself. Pure comparison attribution remains unmeasured.


### Reduce remaining contact management reads (2026-10-13)

User says “试试” following the goal of processing payload once and handing only
necessary integers across stages. Continue the same task; no DAT/BVH, contact
selection, physical law, solver budget, extra synchronization or index tables.
- [x] Prototype candidate-parallel lazy comparisons with cached target data, retaining continuous candidate scheduling and every original winner predicate.
- [x] Validate exact winners/response, nontransitive long buckets, full ordinary/analytic trajectories and reset/operator/source cases.
- [ ] Measure current sparse/dense publication time, full time and L2 traffic; retain only demonstrated improvements and report limits.
Fresh baseline: results/contact-overhead-20261013/baseline. Experiment contract:
contact-comparison-reuse-experiment.md; existing production contact-storage,
vocabulary and dual-state/BSR contracts remain authoritative for unchanged physics.


Two isolated implementations completed; neither adopted. `lazy` defers target
ordered support until the first distance-compatible rival and caches it in local
registers. `distance` keeps the original eager target loading and only delays rival
support until distance passes. Both preserve all original comparisons (including
NaN comparison semantics in the valid-support guard), same candidate scheduling,
original output order and kernel boundaries; no runtime index/allocation added.

Both pass10 validation groups including three1260-frame exact ordinary/mixed/far
trajectories, publication/area/operators/RF/failure/order/multiworld graph/reset.
Both also pass97 injected candidates and a nontransitive distance chain over16
frames, ordinary and analytic. Evidence validate-{lazy,distance}.log and
{lazy,distance}-long-bucket.log under results/contact-overhead-20261013.

Nsight Systems11 restored graph replays per frame,1186nodes, sum of per-node
medians (ms; these are the complete fused publication, not pure comparison):

| version | sparse publication | dense publication | dense all kernels |
| --- | ---: | ---: | ---: |
| baseline first |0.165601|1.207854|13.026891|
| lazy target+rival |0.201441|1.308776|12.859453|
| distance-first rival only |0.175040|1.238478|13.053465|
| baseline repeat |0.164258|1.211950|13.017947|

See exact JSON values in *-stage-times.json. Nsight increments repeat capture suffixes even with force overwrite:
the second baseline lives in baseline-stages.3/4.nsys-rep. It was explicitly
re-exported and analyzed in baseline-repeat-stage-times.json; the initial helper
mistakenly reread baseline-stages.1/2 and its repeat output is superseded. Helpers
now select the latest generated pair.

Lazy AOT publication uses96 registers versus baseline128 in generated-resource
compilation, no spills; Nsight confirms96 for the running lazy artifact. Fewer
registers did not accelerate this kernel. Whole-frame event ABBA (31 replays,5
warmups) dense medians13.945/13.639/13.860/13.987ms for baseline/lazy/lazy/baseline;
other-stage/noise movement does not establish a benefit for the changed stage.

Whole-frame NCU L2: baseline2679.704MB vs lazy2682.339MB; no reduction. Separate
reverse-order distance/baseline capture gives2658.215/2677.356MB (-0.715%), but
DRAM total149.583/134.930MB increases and the changed publication kernel slows.
Sparse L2:504.555→503.538MB (lazy);506.189→503.315MB (distance). Cache/clock control
disabled; reports traffic.ncu-rep and distance-traffic.ncu-rep. These small,
unrepeated whole-frame differences cannot qualify a slower stage for adoption.

A read-only census on exact dense frame1200 gives the mechanism's limitation:
outer1 has14667 hash/identity-eligible potential comparisons, only25 fail distance;
outer20 has13255 such pairs, only26 fail distance (0.17%/0.20%). These are all-pair
upper-bound opportunities, not actual early-exit execution counts. Most pairs
already share the support hash and have distance-compatible geometry. Moving the
distance predicate earlier therefore rarely avoids the full comparison payload,
while adding a branch. Evidence distance-census.json; eager result still bitwise
matches frozen golden. Lazy also avoids some eager target loads, but measured L2
reads do not fall, so no data-traffic benefit is established for it either.

Production source remains byte-for-byte identical to the fresh baseline, including
all previously accepted optimizations.312 production AOT manifest hashes verify;
git diff --check passes. Failed prototypes live only under results. The broader
contact-management overhead and7ms target remain open; this experiment does not
prove that every integer-only handoff or reuse design is impossible.

### libuipc contact-management source review (2026-10-13)

User request: “你看看libuipc的是怎么管理这些东西的”. Evidence collection only;
production algorithms, contracts and mathematics stay unchanged.
- [x] Inspect official libuipc contact generation/filtering, identity/history and indexing/assembly source at a pinned revision.
- [x] Distinguish default IPC from AL-IPC persistent-state requirements.
- [x] Compare with current contact-storage/dual-state/BSR workflow and report transferable designs with source evidence; do not infer speed from code alone.
Review context: contracts/contact-storage.md, contracts/vocabulary.md and the
existing dual-state/BSR contracts, with current experiments recorded above.

Review completed against official spiriMirror/libuipc revision
`9c748a759bb9952a7aeedd59076a70591dc61d6c` (HEAD commit date 2026-09-17), shallow
checkout `results/libuipc-review-20261013`. No build or performance comparison run.
All three research checklist items above are complete; broader optimization tickets
remain open. The production implementation and contracts were not edited.

Upstream paths below are relative to that pinned checkout. Findings are proposals,
not permission to change our contact multiplicity/history or pipeline.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| UIPC-01 | info | Default IPC has no AL multiplier-slot lifecycle; normal contacts are compact PP/PE/PT/EE topology arrays and friction snapshots the previous contact topology/positions. This is a different state requirement from ours. | collision_detection/filters/info_stackless_bvh_simplex_trajectory_filter.cu:689-804,1599-1648 classifies then DeviceSelect::If (no response-equivalence pass here); collision_detection/simplex_trajectory_filter.cu:145-169 copies friction topology; engine/advance_ipc.cu:321-334 snapshots then detects; contact_system/contact_models/ipc_simplex_frictional_contact.cu:310-339 uses previous/current coordinates. | Compare our persistent workflow to AL-IPC rather than equating default IPC state with ours. | done | |
| UIPC-02 | info | AL active identity is an exact 64-bit concatenation of two primitive indices, per contact type. It binary-searches old sorted identities, stable-sorts old/new key-index pairs, flags duplicates, scans, copies old identity/lambda/count, then gathers retained state or initializes new state to zero. No stable physical slot/free-list equivalent is required by this compact-array design. | active_set_system/global_active_set_manager.cu:28-49,200-289,836-948. Counts are read on host at916 and arrays resized. CUB wrappers cuda_tool/cub.h:241-270. | Consider compact identity/state ownership only as a redesign proposal; its global passes/copies are not evidence of lower traffic than our current hash slots. | done | |
| UIPC-03 | info | Our expensive floating response-equivalence filter has no counterpart in the inspected AL merge. Our historical identity matching already uses integer keys too; the additional filter merges distinct identities with equivalent support/weights/weighted normals. These two operations must not be conflated. | Our tile_contact_slots.py:37-67 versus tile_contact_geometry.py:153-208; contracts/contact-storage.md:35,219-221. Upstream AL merge compares primitive-pair keys, not support-gradient payload. | Before proposing integer-only replacement, establish which response multiplicities can be canonicalized exactly; otherwise removing the filter changes physics. No such equivalence proof was performed in this review. | open | |
| UIPC-04 | info | AL reduces new active contacts using earliest incident-vertex TOI, not by floating response comparison: existing pairs excluded, min TOI accumulated at each support vertex, candidate retained if earliest at at least one incident vertex within tolerance. Inactive contacts zero lambda, increment count, decay penalty and retire below0.01. Active-set updates occur at the accepted inner AL solve boundary, not at every backtracked Newton iteration. | active_set_system/global_active_set_manager.cu:60-126,699-836,559-593; al_active_set_math.h:10-52; engine/advance_al.cu:414-438. | Treat candidate policy/update frequency as formulation differences requiring independent validation, not a semantics-preserving optimization for our20x5 solver. | done | |
| UIPC-05 | info | Contact-parallel assembly does read one PT/EE then emit4 gradient entries and10 upper-triangle3x3 Hessian triplets into per-contact ranges, avoiding immediate cross-contact write conflicts. Conflict resolution happens later through sorting/reduction; final global matrix is symmetric BCOO, not our direct BSR. | contact_system/al_simplex_normal_contact.cu:54-118; contact_models/ipc_simplex_normal_contact.cu:256-325; utils/matrix_assembler.h:337-356; algorithm/details/matrix_converter.inl:328-397,463-531; linear_system/global_linear_system.cu:215-237,512-517. | Do not import expanded triplets plus global sorting as a presumed traffic reduction; this is a different tradeoff from existing compressed direct BSR. | done | |
| UIPC-06 | info | Upstream explicitly bypasses a redundant intermediate sort/reduction/distribution when one diagonal receiver owns the dynamic prefix; final global conversion already reduces those raw entries. Multiple receivers still take intermediate conversion/distribution. | dytopo_effect_system/global_dytopo_effect_manager.cu:186-221. AL fused-PCG graph replay is disabled: linear_system/linear_fused_pcg.cu:184-194. | Borrow the ownership principle of performing a necessary reduction once at its final owner; do not assume all mixed FEM/ABD scenes qualify for the one-receiver shortcut or upstream AL execution matches our captured burst. | done | |

Conclusion: libuipc offers concrete compact-key/history and contact-parallel
emission examples, but does not demonstrate an all-fused zero-copy management
solution. Its largest conceptual difference is the set of contacts/state it elects
to maintain. The nearest local unresolved issue is the extra physical-response
comparison across different primitive identities, not that our history lookup
uses floating-point payload. This source review establishes no millisecond or
L2 savings on our Franka benchmark.

### Try compact contact payload after libuipc review (2026-10-13)

User request: “你学习尝试”. Continue the same overhead task with an isolated
experiment. Preserve the accepted compact identity/history separation; do not
copy AL-IPC's distinct active-set selection or expanded triplet pipeline.
- [x] Prototype contiguous per-contact geometry payload using existing allocation, identity buckets and synchronization boundaries.
- [x] Verify exact publication/history/order, nontransitive long buckets, ordinary/mixed/far trajectories and reset/operator cases.
- [x] Measure sparse/dense affected stages, full frame and L2 traffic against the current production baseline; retain evidence even if rejected.
Contract for this experiment: contact-comparison-reuse-experiment.md (appendix).
Unchanged authorities read: contact-storage, vocabulary, dual-state-local-pcg,
local-only-pcg, nonlocal-pipeline, persistent-contact-dedup-check and dual-state-DAT math.

Additional isolated trial: exact canonical-feature provenance in spare permutation
bits. The libuipc lesson is to use sufficient integer geometry identity where it
is provably available; keep the original full predicate for every other pair.
- [x] Implement positive-finite original VV and noncollapsed VE tags, including VE point role; do not certify history fallback, near-zero support or analytic geometry.
- [x] Check43,200 GPU canonical inputs including all24 corner permutations, both signs, all point roles, scale variation, degenerate edges and near endpoints:29,802 same-key comparisons pass the original full predicate (feature-property.json).
- [x] Census dense frame1200 outer1/20:14,641/14,667 and13,227/13,255 eligible potential comparisons certified; all certified same-support payloads are exactly equal, not merely within tolerance. Counts describe all eligible pairs, not dynamic early-exit executions.
- [x] Complete full original trajectory/order/history tests and performance/traffic comparison for the provenance trial.

Implementation incident: the first layout-only smoke ran while the full AOT
selection was still building, using a stale extra producer variant with a new
consumer, and failed with an illegal-address error. It was rerun only after all312
entries finished and passed; partial AOT updates are not a valid runtime test.
The first feature build failed in TileLang unsigned-bound simplification; casting
the small extracted tag to int32 fixes the compile-time error. Both failure logs
remain in the isolated directory; production was unaffected.

Layout trials both pass all10 validation groups and the97-row synthetic
nontransitive/full-hash-collision test (ordinary/analytic,16 frames). Contiguous
layout rejects adoption: dense affected producer+publish+birth sum2.2019ms vs
baseline1.8983ms; full L2 traffic2666.54→2771.50MB, with writes990.19→1095.47MB
and reads1478.12→1477.86MB. Tiled4 also has no convincing benefit: affected
sum1.9388ms vs reverse baseline1.9231ms; L2 reverse comparison2690.08 vs2673.60MB.
Whole time shifts are not attributable improvements when changed stages regress.

First provenance variant passes all10 validation groups and adversarial chains;
its dense affected sum2.01864ms vs paired baseline1.96227ms. Nsight registers:
persistent producer89→90, new candidate producer94→100, fused publication128→137;
no local memory reported. On64K-register SM,128-thread blocks at128 registers can
fit4 blocks by register capacity, while137 (allocation granularity included)
limits this to3. This is a plausible occupancy cost, not a measured stall
attribution. A lazy certified-target version now tests shorter payload lifetime;
no global register cap, FP16 or new allocation is introduced.

All four isolated versions completed the10-group validation suite (publication,
source lifecycle/order, BSR/RF/failure, ordinary/analytic rigid operators, area,
8-world graph/reset and three1260-frame ordinary/mixed/far exact trajectories).
All also pass the97-record injected nontransitive chain plus complete-hash
collision test for16 ordinary/analytic frames. The feature tests clear provenance
on synthetically edited scratch; real generated tagged candidates remain covered
by the GPU property test and dense source census. No physics is changed.

Final provenance + lazy target variant has96 publication registers (down from137
in eager provenance and128 in baseline), but dense affected stages take2.052765ms
vs paired baseline1.916521ms; sparse0.448350 vs0.435130ms. Dense full kernel sum
13.385285 vs12.998061ms. Lower registers alone do not establish a speedup. Eager
provenance dense affected stages2.018641 vs its paired baseline1.962267ms. Four
stages here mean persistent geometry, new physical geometry, fused publication,
and birth; they include geometric/physical computation and are not pure management.

NCU app-range, uncontrolled cache/clock, MB (decimal), one full replay per range:

| variant | sparse L2 total | dense L2 read | dense L2 write | dense L2 total | dense DRAM read/write |
| --- | ---: | ---: | ---: | ---: | ---: |
| paired baseline |507.605312|1488.266816|991.206656|2677.690496|55.681280 /77.080960|
| eager provenance |500.217088|1466.753120|1000.400864|2665.381024|64.674560 /89.367552|
| lazy provenance |504.482656|1481.374336|1009.423392|2689.069568|48.289920 /105.691648|

Eager provenance reduces measured dense reads by21.51MB (1.45%), total by12.31MB
(0.46%), while the changed stages are slower. Lazy provenance total traffic grows.
These single whole-range captures are not isolated comparison-traffic attribution;
no small unreplicated difference is evidence to adopt a slower version.

The corrected census also simulates the original early-exit walk using the actual
captured chain order and the complete predicate: outer1/20 executes4843/4313
eligible comparisons, of which4824/4292 take the exact feature shortcut, with
39692/36685 total chain visits. This is a CPU replay of captured raw inputs, not
an instrumented GPU counter. The earlier14667/13255 numbers counted all eligible
pairs without early exits. The shortcut removes most complete rival-payload
comparisons but leaves roughly37-40K integer chain visits per sampled outer,
all target scheduling and all surviving contact publication/history work.

Decision: reject all four variants for production in this experiment. Preserve
the existing accepted production optimizations. Experiment files, AOT binaries,
NSYS/NCU reports and raw JSON are under results/contact-layout-20261013. All312
production AOT hashes verify, production source is byte-identical to the fresh
baseline and git diff --check passes. Both contiguous/tiled payloads and exact
feature identity were tried, but the contact-management overhead and7ms target
remain unresolved. UIPC-03 remains open: a sufficient identity shortcut was
proved for a subset, not a complete semantics-preserving replacement of response
filtering, and no effective production optimization resulted.

### Unified identity replacement trial (2026-10-13)

User asks whether libuipc-style identity management can remove our extra response
filter, then authorizes “做”. Continue UIPC-03; previous layout/predicate trials
did not test replacement. Contract: contact-identity-experiment.md. Read current
contact-storage, persistent-contact-dedup-check, nonlocal-pipeline, vocabulary,
dual-state-local-pcg, local-only-pcg and dual-state-DAT math before implementation.
- [x] Implement actual identity-owner selection in the existing producer and remove the consumer chain walk, without extra arrays or kernel boundaries.
- [x] Compare exact selected contacts with production on identical sparse/dense inputs and locate the first trajectory-changing identity transition; unchanged historical slot behavior is retained, but full history equivalence fails with the changed active set.
- [x] Measure combined producer/publication cost and traffic; attempt full trajectory validation after frozen selection checks pass. Reject adoption on failed correctness and cost.
- [x] Record concrete limitations and leave the underlying replacement work open.

First classification check: using the old support-zero tolerance for identity
would incorrectly merge28 candidate occurrences across dense frame1200's20
outers (sparse144:0). First dense outer loses one original EE contact: weights
[0.9999768138, 0.0000231974, -0.0192638636, -0.9807361364] have four truly
nonzero corners. Its normal differs from the nearby exact VE contact. This is
not a hash collision. Correct classification uses exactly nonzero weights,
consistent with the original geometry canonicalization contract. CPU replay of
all40 baseline sparse/dense outers then gives0 selected-set differences. Raw
captures and details: results/contact-identity-20261013/audit-baseline.json and
 audit-exact-baseline.json. GPU producer replacement remains under validation.

Completed isolated implementation: two Python source files under
results/contact-identity-20261013/identity/vertex_lab. The existing Heads table
holds open-addressed geometric identities and the original Raw link word holds
the table location. Geometry writes publish before device-scope release/acquire
CAS; full ID/side keys resolve collisions; CAS elects the lexicographically first
original primitive identity, not atomic arrival order. The consumer does one
owner check instead of a chain traversal. No new allocation or kernel boundary.
This borrows integer identity ownership, not libuipc's full CUB sort/scan/compact
state pipeline. The latter was not implemented or benchmarked.

Validation: all312 selected AOT entries built. Independent CPU identity and
original full-predicate oracles agree with GPU owners on40 sparse/dense outers.
Repeated frozen-frame outputs match the original trajectory exactly. Publication,
source lifecycle/order, BSR/RF/failure, ordinary/analytic operators, area and
8-world capsule graph/reset groups pass. Full ordinary trajectory is bitwise
equal through233 frames, then fails at234 (maximum coordinate difference
1.4207093e-5m). Mixed/far full trajectories are not run after this failure; do not
claim full validation. Synthetic collision/concurrency stress is likewise not
claimed as passed by the real-frame owner oracle.

First divergence on identical baseline inputs: frame234 outer7,372 raw records.
Production selects115 contacts, exact feature identity selects116. Candidate
(VT,124,82) has weights [1,-0.9999999403953552,0,-6.33944452488322e-8]
over IDs[124,42,43,84]. Production suppresses it by earlier (VT,42,160), which
has exact VV support[42,124]; distance, signed weights and weighted normals meet
the existing response tolerance. Exact topology keeps the nearly endpoint VE
separate. This is a changed active set, not demonstrated faulty history copying
or atomic scheduling. Together with the dense tiny-EE counterexample, it proves
that neither the existing support tolerance nor exact zeros alone reproduces
the response-equivalence selection on actual Franka inputs. Raw capture:
raw-baseline-234-7.npz; detailed audit: audit-234-baseline.json. Do not widen a
threshold or silently alter the contact law to hide either failure.

NSYS,11 restored replays per frame,20 calls per affected stage, milliseconds:

| stage | sparse baseline | sparse identity | dense baseline | dense identity |
| --- | ---: | ---: | ---: | ---: |
| persistent geometry |0.100705|0.115361|0.266241|0.476292|
| new geometry |0.120320|0.143360|0.313861|0.665442|
| fused publication |0.162592|0.111585|1.197455|0.943144|
| birth |0.050913|0.051712|0.124196|0.125154|
| affected sum |0.434530|0.422018|1.901753|2.210032|
| all kernels |7.430839|7.460135|12.965574|13.306967|

NCU app-range single full replay, uncontrolled cache/clock, decimal MB:

| frame/variant | L2 read | L2 write | L2 total | DRAM read/write |
| --- | ---: | ---: | ---: | ---: |
| sparse baseline |290.684672|194.540128|497.008512|18.268160 /6.472960|
| sparse identity |306.806144|194.631168|513.261344|28.541696 /6.602496|
| dense baseline |1481.333312|998.471616|2678.090912|50.462464 /102.020096|
| dense identity |1440.125056|969.188992|2621.603840|52.465664 /97.147392|

Dense L2 total decreases2.11% but changed stages regress0.308279ms (16.21%).
The producer now executes random full-key probes and ordered atomic owner
election, while publication saves0.254311ms. Combined producer cost grows
0.561632ms. These measurements localize the regression; they do not individually
attribute GPU stalls to atomics, registers or bandwidth. No speedup is established.
Frozen frames are bitwise equal, so these timing comparisons are not made on the
diverged234-frame trajectory. Small sparse timing changes are not adoption evidence.

Decision: reject this exact-topology direct-owner variant. Production source and
all312 AOT hashes remain unchanged (production-unchanged.json); diff check passes.
UIPC-03 remains open. A full sorted compact libuipc state port and a correct fast
replacement of response equivalence remain unimplemented, not disproved by this
failed direct-table variant. User acceptance of the trial is “做”; it does not
waive physical validation or the constraint against extra serial stages.

### Source-derived libuipc sorted management port (2026-10-13)

User: “移植测试 而且我觉得你这个实现的很垃圾 不然怎么可能变简单了反而更慢了？”
Continue the existing management task. Previous direct-map results do not test
the upstream sorted algorithm. Contract: libuipc-contact-management-experiment.md.
- [x] Port upstream stable CUB sort, duplicate flags, scan, temporary old-state copy and compact state gather; retain original identity-before-history semantics.
- [x] Feed actual consecutive sparse/dense/transition inputs and verify full history ownership with an independent reference, including empty/birth/retire/duplicates.
- [x] Measure complete passes, host-count handling and graph padding separately, plus L2 traffic; compare raw and response-selected contact sets.
- [x] State actual integration/adoption status and reasons without claiming component timings are whole-frame speedups.

Source-derived component lives under results/libuipc-port-20261013/manager.cu,
with upstream LICENSE and NOTICE. This is the actual stable CUB64-bit SortPairs,
adjacent unique flags, ExclusiveSum, three old-state copies and compact gather,
not the previous custom hash implementation. Binary search excludes already-old
new candidates; old-before-new stable ownership and inactive filtering retain the
upstream semantics. Blocks use the upstream occupancy-selection rule. CUB scratch
is preallocated and reused per primitive type. No build/allocation is timed.

Explicit adapters: pointer-based buffers replace upstream view wrappers; our
existing eligibility/retirement masks replace the unrelated AL-IPC TOI policy.
The scalar mode really carries double lambda (upstream Float=double) and int
counter. The complete history mode carries our30 existing stored words; minimal
mode carries previous normal3, multiplier3, stiffness1 and episode1 (8FP32 words)
plus a counter. Current geometry must still be published by its own producer in
an eventual integration. SoA history avoids strided per-record loads; scalar
mode performs native double copies. C++ update_many handles the host-count loop,
so its timing does not include Python per-update dispatch. The manager and its
current buffers are outside production.

Verification:734 cases cover actual60 outer inputs (20 each at frames144,1200,
234), raw and response-selected identities, exact-size and padded execution,
independent CPU dictionary ownership, bitwise history, empty input/results,
high-index keys, duplicates, retirement and same-epoch no-rebirth. Another66
checks cover60 consecutive in-place history transitions, retained nonzero decay
counters and changing device counts under one captured graph. All800 pass.
Benchmark scalar/minimal variants additionally check every input against their
own bitwise oracle before timing. Re-capture matches all sorted input identities,
semantically active history and masks; positions/body poses exactly match the original golden at
all three frames. This validates the replay input, not a ported full simulation.
The unused area-off Data6:12 channels differ in stale contents as slot allocation
order varies; they are not physical history. All other24 stored words match.
The minimal8-word transfer excludes those channels. The30-word diagnostic still
copies every supplied bit correctly against that input's own reference.

Capture incident: restoring the modern234 snapshot while forcibly zeroing the
alternating-source selector caused a diagnostic failure. The old144/1200 snapshots
need selector initialization; the modern234 snapshot already stores its correct
selector. Preserving it fixes the capture and the golden-state check passes.
An initial Python module name collided with manager.so; the native ABI library
is now libmanager.so. Preliminary AoS/full-independent-workspace measurements
are retained but superseded by the SoA/reused-workspace port reports.

Raw identity selection is not the original response-equivalence selection.
Dense first outer yields19,557 exact primitive identities versus14,733 selected
responses; sparse first outer104 versus43. Selected-input mode preserves the
original selected set exactly but does not remove the cost of producing that
selection. No geometry-feature key or new threshold is silently substituted.

Final NSYS files port.1..12.nsys-rep,7 repetitions each. Every test frame has20
outer refreshes and two mesh primitive types (40 merge invocations). GPU work is
the median sum of kernels, device copies and memsets; elapsed also includes idle
gaps and, in source mode, CPU count synchronization. These are component timings,
not whole physical-step times. Exact active-size graph modes know their counts
from the recorded input, so they are favorable frozen-replay measurements, not
a solution for unknown live GPU counts. Padded graph uses device counts with the
safe131,072-row union bound per type and performs all bound-sized copies.

| mode | sparse GPU work ms | dense GPU work ms | sparse elapsed ms | dense elapsed ms |
| --- | ---: | ---: | ---: | ---: |
| source C++ host-count loop,30 words |1.586217|3.822999|4.999824|11.652403|
| active-size graph,30 words |1.483183|3.978252|1.621885|5.278845|
| active-size graph,upstream double lambda |1.297136|3.423764|1.446097|5.010288|
| active-size graph,8 necessary words |1.355310|3.373335|1.497151|4.129334|
| selected-input active-size graph,8 words |1.343697|3.558420|1.600444|4.724161|
| padded dynamic-count graph,30 words |6.513554|6.874478|7.112940|7.367019|

Sparse exact-size captures execute240 kernels; dense exact-size and all padded
captures execute600. In the minimal dense case, CUB sorting alone is2.293636ms;
key generation/binary search0.145855ms, flags0.051710ms, scan0.135424ms and gather
0.172799ms. Device copy and memset medians are0.155519 and0.419292ms. Category
medians need not sum exactly to the median of per-replay totals. This directly
localizes the port's cost to repeated full sorting and many launches, rather
than geometric evaluation. Even old sorted contacts are included in each sort,
as in the inspected upstream code. No per-kernel stall attribution is claimed.

Nsight attribution correction: NVTX CPU time-window membership omitted some GPU
activities on this host. Final analysis joins activity to issuing CPU API
correlation IDs, verifies fixed launch counts per replay and accounts for every
captured kernel. Do not use preliminary uncorrected timing JSON. Raw reports are
preserved. Final summary is summary.json, detailed samples port-timing.json.

NCU final traffic-port.ncu-rep, full20-update component replay, decimal MB,
uncontrolled cache/clock (single sample; small sparse differences are not robust):

| mode | sparse L2 total | dense L2 read | dense L2 write | dense L2 total |
| --- | ---: | ---: | ---: | ---: |
| full30 words,active-size |3.756544|160.392032|183.279264|347.875200|
| minimal8 words,active-size |4.851840|102.049280|96.162080|202.410944|
| selected input,8 words |11.540608|92.864032|81.631744|178.633344|
| padded dynamic count,30 words |2084.161984|1162.951936|1092.458912|2261.924352|

These numbers exclude geometry, contact force, support/index rebuilding and BSR;
they must not be compared to prior whole-frame L2 totals as a traffic reduction.
All20 replay inputs are stored for the test; fixture storage is not claimed as
production workspace. Buffers for sorting/copying/output are shared per type.

Decision: the requested source-derived management port and component tests are
complete, but this unmodified sort/compact schedule does not justify production
integration into the20-refresh path. No full simulator port or whole-frame
speedup is claimed. Actual compact-row integration would still replace stable
slot ownership, remap support references and verify full ordinary/mixed/far
trajectories. Those changes are not implemented. Simply removing response
selection changes the active set; preserving it retains its cost in addition to
the measured manager. UIPC-03 and the7ms target remain open. Production Python
source is byte-identical to the pre-trial baseline; all312 AOT hashes verify and
git diff --check passes.

### Generation-side identity and history integration (2026-10-13)

User: “那你做”, following the explicit request to unify identity at contact
production and remove the extra floating response-matching layer.
- [ ] Derive identity from canonical contact geometry in the producer, covering the known tiny-weight false merge and near-endpoint missed merge.
- [ ] Integrate identity ownership with selected primitive history and publication in the real simulation path; no appended sort manager or hidden response-filter fallback.
- [ ] Verify selected sets, histories, lifecycle and ordinary/mixed/far trajectories against the unchanged baseline; retain all failed inputs.
- [ ] Measure complete changed stages and whole-frame time only on physically equal cases; adopt only a correct beneficial result.
Contracts inspected: contact-storage, persistent-contact-dedup-check, vocabulary,
nonlocal-pipeline, contact-identity-experiment, libuipc-contact-management-experiment.
Math reference: dual-state-dat (unchanged). UIPC-03 remains open.

Integrated trial results: isolated three-file implementation lives under
results/contact-generated-identity-20261013/generated/vertex_lab. Producer-local
mesh and analytic feature qualification elects one identity owner in the existing
head allocation; that owner carries the original representative and known slot.
Publication no longer performs candidate-pair floating response comparisons.
No added kernel or array; no sorted manager appended. This implements the
proposed producer-to-history-publication path, not feature-persistent AL history
migration (which would change the existing law).

Correctness findings before the user's timing-priority steer:
- 60 ordinary sparse144/dense1200/transition234 outer selections match the original
  full predicate; ordinary1260-frame q/body poses are bitwise equal.
- Publication, support/source lifecycle, BSR, ordinary/primitive operators, area
  and 8-world60-frame capsule reset checks pass (seven groups).
- Initial analytic primitive-only identity leaves53 candidates in mixed frame1.
  Correct production selection is26, not42. The earlier42 diagnostic incorrectly
  used the new exact-key corner permutation to compare tolerant analytic points;
  independent support sorting fixes this oracle. Production baseline confirms26.
- Adding canonical sphere/capsule-versus-vertex/edge qualification makes mixed
  frame1 exactly match and passes all20 selection checks. Mixed full run then
  first diverges at80, max soft position difference0.00017989m; far at819,
  max2.2351742e-7m. No physical adoption claim; these remain unresolved failures.
- Actual production point-triangle closest geometry at a constructed shared
  vertex produces A~C and B~C but A!~B under the old predicate. Local reference
  identity merges all three and selects1 instead of2. This is a geometric test,
  not arbitrary injected normals; synthetic-geometric.json preserves inputs and
  predicates. The separate GPU-predicate replication script is prepared but not
  executed at the user's request to prioritize timing. CPU predicate on the
  GPU-produced geometry exposes the mismatch. A static per-record equality key
  cannot represent this nontransitive relation for every candidate subset while
  preserving the original pairwise suppression rule. No threshold was retuned.

Measurement requested by user: “先把他妈的timing搞出来啊 这是重点啊”.
Measured original vs integrated experiment on restored ordinary144/1200 states,
20x5, RF on, dt1/120. Frozen final q/body poses match bitwise in both variants.
No timing from divergent capsule trajectories is used.

| stage,20 refreshes | sparse baseline ms | sparse experiment ms | dense baseline ms | dense experiment ms |
| --- | ---: | ---: | ---: | ---: |
| persistent geometry |0.094719|0.116192|0.268959|0.480509|
| new geometry |0.114176|0.147903|0.316765|0.776889|
| selection/publication |0.158143|0.111007|1.221535|0.937080|
| birth |0.047263|0.051007|0.124736|0.124000|
| changed sum |0.414301|0.426109|1.931995|2.318478|
| all GPU kernels |7.080272|7.445131|13.034456|13.400750|
| unprofiled full-frame CUDA event median |7.297024|7.349760|13.040640|14.091152|

Stage timings are sums of per-launch medians across11 restored Nsight Systems
replays. Whole-frame event medians are a separate unprofiled run with26 retained
samples after5 warmups; they include launch/replay gaps. Do not subtract numbers
across these two measurements as an attribution of idle overhead. GPU clock/cache
were not locked. Dense changed stages regress0.386483ms (20.0%): publisher saves
0.284455ms, producers grow0.671674ms. This localizes regression to generation
with local feature classification and random key probes/atomic owner election;
it does not separately quantify their stall/register/atomic contributions.
No speedup demonstrated; this integrated identity implementation is not adopted.
Raw reports, event samples and full summary: results/contact-generated-identity-20261013.
Production Python and AOT hashes remain unchanged; UIPC-03 and7ms target stay open.

Build/test incident: one audit was accidentally started before the all312-entry
AOT manifest completed. Its mixed old/new ABI results are quarantined under
build-incomplete-run and excluded. The final60-outer audit ran only after the
successful complete build; final analytic build also completed312 entries.

### Complete replacement design and history resource analysis (2026-10-13)

User requests (1) a complete replacement of the old ID chain, genuinely simpler,
and (2) a theoretical L2/shared/register analysis including adverse effects.
Only unified identity and compact history remain in scope; no CUB management
port or new assembly scheme. Design only, no production implementation requested.
- [x] Trace existing identity/history/order owners and specify their replacements.
- [x] Specify one-key generation, uniqueness/history resolution, lifecycle,
  support publication and endpoint update without an appended second owner.
- [x] Account for removable payload and mandatory/new work, including lost old
  primitive geometry prelookup and static feature-topology lookup costs.
- [x] Explain history32-byte layout's possible sector savings and regressions;
  distinguish storage bytes, L2 transactions, shared allocation and register life.
Design saved in contracts/contact-unified-chain-design.md as an independent
proposal; it does not amend the production workflow or math. Existing UIPC-03
remains open. The fundamental semantic change (exact features replace tolerant
response matching; history follows feature; ordering follows new key) is explicit.

Correction to preceding chat: absence of full-history copies does not imply
absence of a layout benefit. Scattered SoA slot gathers can overfetch sectors;
32-byte AoS history may reduce that. Dense/coalesced and single-field consumers
can see little benefit or regress. Production publish_geometry reads oldnormal
fromData3:6 and multiplier/stiffness fromState0:4; episode is separate. These are
8words, not a30word physical-history payload. Mere repacking does not reduce their
8live FP32 registers, and no shared history staging is present to remove.

No benchmark/compilation resumed for this design task. The interrupted chain
experiment is still unmeasured, not evidence for this proposed full replacement.

### Clean complete identity replacement (2026-10-13)

User: “做干净”. Implement the approved complete replacement, preserving the fast
source/AOT baseline for comparison. Scope: unified physical identity and direct
compact history, no new CUB pipeline or assembly redesign.
- [ ] Replace primitive-owned IDs, response matching and ordering by one feature key.
- [ ] Remove replaced lookup/matching/storage, not overlay a new identity system.
- [ ] Direct compact history without a pack pass or second authoritative copy.
- [ ] Small lifecycle/coverage/operator checks, then sparse/dense complete-chain timing.
- [ ] Only adopt if timing and physical acceptance pass; retain fast baseline otherwise.
Contract: contact-unified-chain-design.md; existing contact-storage.md and
dual-state-dat math define unchanged AL/friction/episode laws. UIPC-03 stays open.
Implementation and baseline copies: results/contact-unified-chain-20261013.

Pre-adoption checks found a design defect: refreshing a reduced PP feature alone
cannot see migration into its parent face. GPU counterexample saved in
results/contact-unified-chain-20261013/feature-transition.json: point moves inside
a triangle while both the obsolete PP and current PT gaps remain below radius.
The proposed owner would retain two compressive constraints. No production change.
Correct the geometric refresh input, not identity ownership: two support-feature
references reuse old cached-normal fields, and candidate geometry includes them.
No old primitive ID lookup or history owner is restored. First prototype timings
and trajectories are diagnostic, not acceptance of the defective retention rule.


2026-10-13 validation outcome: **not adopted; task remains incomplete**.
The isolated body-BSR path replaces old primitive lookup/float response matching
with exact feature ownership and direct 32-byte history. No packing pass or new
assembly scheme. Retention must refresh its full geometric carrier; unchanged-key
retained contacts now keep that support and skip redundant owner selection.
Only births/changed keys elect the minimum support. PP-to-PT GPU regression passes;
ordinary/sphere/area small checks pass unchanged force/K algebra and unique keys.

Latest event run: sparse6.930ms, dense9.953ms. Same-session baseline dense runs
10.31–10.66ms; noise prevents a robust final gain claim. Before the retained-owner
shortcut, corrected-carrier NSYS kernel sums were10.161ms baseline/10.136ms new;
publication regressed0.9374→1.1380ms and offset geometry/history savings. Earlier
L2/DRAM reductions measured the rejected reduced-only prototype, not final source.

Ordinary1260-frame transport passes no-early-release, but first-clamp maximum
position difference is0.010095m; no baseline-shape equivalence claim. Mixed1260
fails second grasp: relative drift0.121683m against0.026163m patch-diameter bound,
while the accepted mixed trajectory passes at0.002998m. Zero solver diagnostics
and small operator tests do not override this physical failure. The precise cause
of the mixed regression is unresolved; feature/history transitions and summation
order changed but are not individually proven responsible. Far run not started
after this failed acceptance gate. See results/contact-unified-chain-20261013/status.json.

Remaining complete-replacement work is explicit: native VBD/soft-only generation
has not been migrated, inactive resident/legacy references remain, and a full AOT
build/route audit is outstanding. No partial ABI replacement was copied into src.
A byte comparison of1137 preserved baseline production files, including artifacts,
found zero changes and zero new production files. Candidate stays isolated and
labelled NOT ADOPTED. UIPC-03 and the complete-replacement checklist remain open.

### Repair isolated unified-identity grasp regression (2026-10-14)
User: “抓取回归只是一个小bug。修复它”.
- [x] Locate the second-grasp failure using unchanged model, controls, friction and20x5 budget.
- [x] Fix the responsible implementation defect in the isolated unified candidate.
- [x] Verify contact invariants and replay ordinary/mixed/far grasp cases, then timing.
Production adoption remains gated by complete-route compatibility and validation;
this request continues the authorized unified identity/compact-history work.

Diagnosis correction (2026-10-14): the isolated trajectory.py replayed all archived
controls, omitting the actual demo's frame601 second-grasp planning from accepted
cloth and its live gravity feedforward. franka-cloth-fold.md already requires this
planning operation. Saved trajectories are not an equivalent controller after
first-fold cloth positions change. The candidate's frame600 target patch is about
2cm from the archived target; this is a controller/test mismatch, not evidence by
itself of broken contact-force algebra. The fixed-control failure remains recorded.

Controlled intervention check-grasp-plan.py: preserve every first600 position and
pose bitwise against the failed run, retain all archived feedforward efforts,
change only references from frame601 using the unmodified production planner.
No kernel/physics/solver change. Second-grasp drift drops0.121683→0.003518m and both
folds pass the unchanged0.026163m transport bound. This isolates an omitted planner
operation as a sufficient cause of the reported grasp failure. It does not prove
all new-vs-old contact/history differences physically equivalent.

The trajectory harness now defaults to the real demo controller (existing planner
and live gravity feedforward); --mode frozen explicitly preserves replay testing.
It records planner provenance, current patch targets and both pass/fail outcomes.
Ordinary/mixed/far full-demo validations remain pending. No production kernel edit.

Repair completed in isolated candidate (2026-10-14), not production adoption:
- [x] Locate original second-grasp failure and distinguish fixed-replay/controller omission.
- [x] Fix retained-contact history loss at closest-feature transitions.
- [x] Verify local history/force/K, ordered BSR support, full scenarios and timing.

The controller-only correction was insufficient: pre-repair full-demo ordinary
and far both dropped the second grasp (0.149243m drift); baseline full-demo ordinary
passed at0.016003m. Thus the repair includes actual contact lifetime correction,
not simply retargeting the hand. An elected retained carrier now preserves lambda,
stiffness and episode across closest-feature change, with signed-incidence normal/
multiplier conversion and unchanged existing alignment/Coulomb transport. Exactly
one elected old history is used; histories are never summed. Existing retirement
invalidates rekeyed BSR corners without freeing their live slot. Current candidate
ownership replaces old-slot lookup, and the now-unused native hash construction
is removed. No new kernel, serial boundary, per-contact allocation or tuning.
The independent design contract records the corrected lifetime semantics.

Final small oracles verify20 ordinary and98 capsule feature transitions, plus16
area-path transitions; force/K agree with the independent old response-law oracle.
Current key uniqueness and exact per-vertex BSR corner/source ordering pass.
Geometry duplicate consistency was checked at the last refresh of each of1100
pre-repair frames; these sampled refreshes showed no candidate payload mismatch.

Final1260-frame results, second-grasp maximum relative drift (limit0.026163m):
| scenario | final drift m | result |
| --- | --- | --- |
| original mixed controls, unchanged |0.00411986 (before0.12168312)|pass|
| actual demo ordinary |0.00846665|pass|
| actual demo mixed |0.02005362|pass|
| actual demo far capsule |0.00846665|pass|
Both grasps pass in every listed run; all solver diagnostics are zero. Far cloth,
original robot geometry/poses and controls are bitwise equal to ordinary. The final
orientation simplification/hash cleanup preserves full trajectories bitwise against
the initial history-continuity fix. Rendered fixed-control before/after frames
confirm attached transport at1028 and released cloth at1260; video grasp-repair.mp4.
No baseline-shape equivalence claim is made for the new identity/history rules.

Final same-protocol timing uses64 queued restored-state replays, discards8 warmups,
and records each step between GPU events; state copying is outside events. Avoids
per-sample host synchronization/idle; every replay's positions are checked bitwise
and every diagnostic checked. Baseline sparse6.003/dense10.889ms; corrected candidate
sparse5.937/dense10.378ms. Historical9.95ms single runs are not the final comparable
pair. No new L2 or register measurement was made for this repair.

Evidence: results/contact-unified-chain-20261013/grasp-repair-validation.json and
README.md. This closes the isolated grasp regression only. The complete identity
replacement/UIPC-03 remains open for other routes, stale references and full AOT
validation. Production1137-file comparison still finds zero modifications.

### Repaired identity/history timing attribution (2026-10-14)
User asks how far the two major costs decreased and how much overhead the repair adds. Read-only evidence collection; no production/algorithm edits.
- [ ] Profile preserved fast baseline and final repaired candidate on identical sparse/dense restored-state fixtures.
- [ ] Separate identity/history management, support maintenance, and whole-frame cost.
- [ ] Quantify repair-only delta against an isolated reconstruction, or explicitly identify attribution limits.
Contract: contact-unified-chain-design.md; retain unchanged AL/friction laws and20x5 RF.

Timing attribution completed: repair-cost-summary.json, analyze-repair-cost.py and repair-cost-{baseline,pre_repair,unified}.{1,2}.nsys-rep/sqlite. Eleven restored-state graph-node replays per fixture; labels split clear versus endpoint finish by verified launch sequence. Pre-repair reconstruction copies final package and restores the three archived pre-history-transfer sources, then rebuilds affected AOT/native artifacts in pre_repair only. No production/final-candidate edits.

Dense20-refresh per-launch median sums, milliseconds:
| cost | fast baseline | before repair | final repair |
| --- | ---: | ---: | ---: |
|matching_publication|0.934936|0.983735|1.012670|
|history_update|0.333318|0.268679|0.269096|
|slot_history_publication|1.451877|1.447840|1.472521|
|support_index|0.743342|0.714607|0.646768|
|geometry_refresh|0.461933|0.373739|0.376039|

Publication regresses versus fast baseline; endpoint history saves time, but these two alone have no net gain. Full slot/history/publication includes clear, retire and birth. Support and geometry account for remaining savings; DAT excluded. Repair alone adds about0.029ms publication, while removal of obsolete hash maintenance saves about0.070ms in support reset+emit. These are observed pre/post stage deltas, not an isolated instruction ablation; histories can alter subsequent work. No new kernels or synchronization boundaries. Kernel sum baseline10.168/final9.954ms is a profiler measurement, not the prior unprofiled10.889/10.378ms event pair; do not subtract across protocols. Sparse profiler baseline5.516/final5.647ms shows no dependable sparse speedup. Compact history layout has no standalone timing because history transport also occurs in publication/geometry. No new traffic counters.
Checklist: [x] baseline/final stage profiles [x] separated stage groups [x] reconstructed pre/post repair with attribution limits. Production adoption/full-route issues remain open.

### Final repaired candidate traffic comparison (2026-10-14)
User asks whether traffic is also effectively unchanged. Read-only measurement using the existing mathematical-algorithm workflow. [ ] Measure fast baseline/final repaired L2 read, write, total and DRAM bytes on restored dense1200,20x5 RF. [ ] Repeat to assess cache variation and distinguish whole-frame traffic from per-stage attribution. Existing traffic.json is rejected-prototype evidence and must not be reused as final. No code/contract/physics edits.

Final repaired traffic measured successfully using previously authorized sudo for hardware counters; no driver configuration changed. Two app-range passes per variant, baseline/unified/unified/baseline order; same dense fixture, history14404->14404; final live baseline14724/candidate14726. State restore excluded, all existing repeatability/diagnostic checks passed. No per-stage counter attribution or baseline/candidate physical-equivalence claim.

| metric, decimal MB/frame | fast baseline mean | final repaired mean | delta |
| --- | ---: | ---: | ---: |
|lts__t_sectors.sum|2670.149|2384.985|-10.68%|
|lts__t_sectors_op_read.sum|1479.327|1261.979|-14.69%|
|lts__t_sectors_op_write.sum|992.536|936.298|-5.67%|
|dram__bytes.sum|127.861|93.903|-26.56%|

Total L2 includes other operations, so read+write need not equal total. DRAM varies across samples with cache state; report ranges as well as means. Lower traffic does not establish bandwidth saturation or identify publication stalls; observed publication time still rises. Do not use NCU-instrumented event values as simulation latency. Evidence repair-traffic-summary.json and repair-traffic-{baseline,unified}-{1,2}.ncu-rep. [x] final hardware traffic [x] repeat and attribution limits. Historical traffic.json remains pre-fix evidence.

### Locate publication efficiency regression (2026-10-14)
User requests investigation of why lower traffic did not produce proportional speedup. Read-only experiment; no algorithm changes. [ ] Verify final kernel resource usage. [ ] Compare representative publication hardware counters and launch/workload. [ ] Attribute bytes, requests, instructions and stalls without confusing instrumented time with ordinary latency. [ ] Record causal limits and actionable source locations.

Publication counter investigation complete for representative dense outer10/20.
Evidence: publish-counter-summary.json, publish-counter-{baseline,unified}-{10,20}.ncu-rep/csv, publish-input-analysis.json, publish-support-redundancy.json, capture-publish-inputs.py. Counter collection is application replay7passes, graph node, cache-control none, clock-control none; node indices568/1128 verified against prior NSYS1186-node sequence, grid128/block128 and exact register counts. Hardware-local traffic exists despite NSYS localMemoryPerThread=0; earlier commentary claiming no spill was too strong and is corrected. Local traffic falls sharply in the repaired candidate, not an increase.

| publication outer10 metric | fast | repaired |
| --- | ---: | ---: |
| registers/thread |128|117|
| register-limited resident blocks/SM |4|4|
| executed warp instructions |924972|678212|
| global load requests |81352|59936|
| global load32B sectors |774997|757618|
| global store32B sectors |353469|382807|
| sectors/global-load request |9.526|12.640|
| active-warp long-scoreboard fraction |60.63%|64.55%|
| active-warp LG throttle fraction |21.37%|23.24%|
| eligible warps/scheduler active cycle |0.1048|0.0749|
| L2 sectors |785243|693519|

Outer20 confirms load requests80784->59727, load sectors776162->759649, store sectors353418->383002, instructions923299->654458, LG throttle20.43->24.15%, eligible warps0.1029->0.0743. Long-scoreboard share66.06->65.63% is roughly unchanged there, so do not claim a universal increase. Branch-resolution stall is about1% in both; generic atomics471->471 at10,467->467 at20; reductions1850->1857 and1847->1851. Active lane average improves21.13->24.61 (outer10), despite branch uniformity85.89->82.64%. Registers/occupancy, excess arithmetic or increased atomic instruction count do not explain the regression. Neither atomic contention nor each stalled PC has been individually isolated.

Interpretation: instruction count and L2 bytes decrease, but near-SM global load-sector work hardly decreases (~2.2%) and global store sectors rise~8.3%. Global load+store sectors are about1% higher. Remaining scalar/scattered requests and dependent loads still dominate active-warp wait behavior. These are hardware request/sector counters, not a claim of peak-bandwidth saturation. Counter time is instrumented and is NOT normal kernel latency; use existing NSYS publication0.935->1.013ms. Higher sectors/request partly reflects changed instruction mix, not proof that every individual access became less coalesced.

Source-level finding: unified/tile_contact_geometry.py183-184 unconditionally writes the retained carrier support from G8/9 back to slot Data3/4. persistent_geometry reads this same slot support and passes it unchanged to stage_response; matched_slot in the active body-BSR publisher is only a retained source. Separate eager input captures (positions bitwise equal to graph) at1/10/20 verify14404/14729/14726 retained candidates, zero support differences. Published retained owners are about14.7k; two scalar stores each explain an estimated~29.4k extra scattered32B store sectors per outer, very close to observed+29338/+29584. This is a verified redundant store and a plausible large contributor to extra store work, not a timed deletion ablation and not proof it explains all0.078ms.

Compact32B history remains scalar indexed State[world,slot,k] in publish_geometry, not a vectorized history packet. Exact selected slot footprints show old SoA and new AoS both already scatter: for one scalar field atouter10,14589 vs14718 sectors (~0.9% difference), so do NOT attribute the overall32% sectors/request increase specifically to AoS disrupting contiguous old accesses. Compactness can reduce lower-level sector fetches without reducing repeated per-field near-SM requests. feature_ids also reconstructs topology with dependent integer loads, and bucket links retain serial dependencies. Their individual costs have not been ablated.

Next proposed change: eliminate proven retained-support writeback; use vector history loads/stores and resident reuse while preserving packet size and lifecycle. No algorithm change implemented under this diagnosis request. [x] resources [x] two representative hardware comparisons [x] actual input/source verification [x] attribution limits. No production edits; complete replacement remains pending.

### Audit implementation against user's five-row replacement table (2026-10-14)
User asks whether all promised deletions were implemented, whether only little work remains, and whether unchanged memory pressure alone explains modest speedup. Read-only audit of isolated repaired body-BSR candidate; no production/contract changes.
Checklist: [x] generation [x] dedup/history lookup [x] history maintenance [x] publication/order [x] next-round transport; distinguish removed work, replaced work and baseline-already-absent work.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| UIPC-TABLE-01 | P1 | Generation is not the table's pure existing-result-to-ID operation: some mesh/analytic cases recompute canonical geometry; atomic bucket insertion remains, although producer atomic winner election is absent | isolated tile_contact_dedup.py:42-47 calls primitive_distance/mesh_geometry;61 atomicExch inserts bucket | Revisit producer canonical geometry reuse; distinguish bucket construction from winner election, do not call all producer atomics removed | open | |
| UIPC-TABLE-02 | P1 | Lifecycle differs from simple new-ID initialization: feature transition inherits elected carrier history and handles orientation/rekey/index invalidation | tile_contact_geometry.py:65-88,169-184; previously verified grasp regression from cold-start transitions | Preserve verified history continuity while simplifying its implementation; do not remove solely to match the abbreviated original table | open | |
| UIPC-TABLE-03 | P1 | Ordering is by new key but sorting/merging and rank/source maintenance are not removed | burst/bsr/contact_index.cuh:11-31,105-145; old hash construction removed, ABI fields still resident | Separate necessary contact-to-vertex support/order work from obsolete old-ID mapping; do not advertise changing comparator keys as deleting ordering work | open | |

Dedup/lookup is substantially implemented in active body-BSR: floating response matching and primitive-ID prelookup removed; retained producer carries slot, current integer-key bucket elects unique owner, only that owner transports history. It is NOT direct old-slot lookup solely by current ID on feature transition. Parent carrier references remain geometry inputs, not a separate indexed physical identity. Direct frozen BSR input writing, no independent history copy/packing pass, are implemented; however the preserved fast baseline already fused direct input writing, so their absence is not an additional speedup of this experiment. No new kernel boundaries;1186 nodes remain in the profiled dense graph. New candidate still has28137 raw candidates versus14723 unique contacts atouter10, so substantial generation, duplicate traversal and per-contact history/force/index work remains.

Conclusion: not all five rows are implemented literally, and the performance expectation overestimated work that would disappear. Some work was replaced rather than deleted, some corrections added continuity work, and some promised deletions were already absent in the fast baseline. Measured remaining near-SM scatter explains limited efficiency of the implemented change, not proof the full proposed simplification was completed. Complete replacement and performance target remain unresolved. Production remains unchanged.

### Clarify libuipc versus direct ID-to-slot goal (2026-10-14)
User asks whether libuipc represents the simplification goal. [x] Inspect preserved upstream source rather than extrapolate from our implementation. Source at9c748a7, results/libuipc-review-20261013/src/backends/cuda/active_set_system/global_active_set_manager.cu:836-948 explicitly collects old/new pairs, stable CUB SortPairs, adjacent duplicate flags, ExclusiveSum, temporary history copies, gather and compact resize. It does not use our candidate linked buckets or stable free-list slots, but neither does it eliminate collect-and-deduplicate work or directly resolve a persistent fixed slot. Identity is primitive-pair per contact type, not the proposed cross-type closest-feature identity. Borrowable ownership simplification is one contact identity controlling state; exact implementation entails global sort/scan/copy, which the user excluded. Previous message suggesting directID->unique fixed slot describes a different design, not libuipc's actual manager. No performance or code changes.

### TODO: complete contact-management simplification (2026-10-14)
User requests a TODO checklist whose goal is complete simplification, without compatibility-driven patches. This turn records the plan only; no implementation or main contract change. Reuse mathematical-algorithm-development workflow. Preserve prior constraints: BSR+burst, no GJK restoration, no CUB active-set sort port, no second assembly route, no additional serial/synchronization passes for nominal fusion, no new auxiliary index for compressed BSR. A single necessary identity lookup must be distinguished from removable duplicate bookkeeping.

- [x] Define one contact identity and its lifetime before implementation. Specify which nearest-feature transitions preserve the same physical contact/history, when a contact begins/ends, and how duplicate producers agree. Geometry support is computation input, not a second indexed identity. Validate transition examples without cold-starting a continuing grasp. Do not defer these decisions to repair branches.
- [x] Write the complete replacement design, including one authoritative contact-state representation and one identity-resolution structure. Explicitly choose address/compaction policy and count every mapping, pass, temporary and history move. A64-bit key is not automatically a directly addressable slot. Do not promise removal of both lookup and compaction work without a concrete design. Current candidate chains, old slot bookkeeping and compact arrays must not coexist as redundant owners.
- [x] Make generation emit canonical ID and geometry once. Remove redundant canonical geometry reevaluation by deriving consistent orientation/weights from the producer's closest-feature calculation; remove full candidate linked-list storage. Allow only the necessary insertion/identity coordination, not a second owner election. Prove duplicate-producer consistency and count unavoidable geometric evaluations.
- [x] Replace dedup/history resolution as one complete operation. One ID owns one current entry and one history; duplicates do not create retained candidate chains. Delete floating response comparison, primitive-ID lookup, support-based compatibility representative selection and obsolete hash construction. Necessary closest-feature lifetime handling must follow the design, not disappear under a different name.
- [x] Replace history storage/read/write together. One authoritative compact record; vector loads/stores and reuse already-loaded values. Delete mirrors, independent packing/migration passes and unchanged support writeback. Retain normal/AL/friction/episode semantics; test real feature transitions.
- [x] Publish directly to the existing BSR input format. Retain only support adjacency/order needed by BSR, with ordering from the same ID. Remove old-ID comparator/mapping/rank structures made obsolete by the chosen storage design. Account for any unavoidable new row references; do not claim necessary adjacency disappears merely because identity is unified. No new serial boundary or assembly scheme.
- [x] Delete superseded implementations, legacy compatibility branches, dead ABI fields, unused buffers and artifacts after replacement validation. Cover every supported route or explicitly retire an unused route; do not keep a runtime fallback. Keep the original fast package only as an offline reference, not a selectable production backend. Update the experimental contract before implementation and final production contract only on authorized adoption.
- [ ] Acceptance: small uniqueness/lifetime/operator tests; ordinary/near/far capsule1260-frame grasp regressions; unchanged20x5 RF/physics; same sparse/dense fixtures, complete-stage and whole-frame timing, L1 requests/sectors, L2/DRAM, registers/local traffic, launch/pass counts and candidate/unique counts. Count all costs, including packing/remapping/ordering. Final dense target remains<7ms; report intermediate wins separately. Prove deletions by active-path and allocation audit, not only renamed functions. Remove superseded trial code after evidence is preserved. No success claim from bytes alone.

Completion is a single supported production chain with fewer actual passes/accesses and passing behavior/performance, not retaining the old architecture with more compatibility conditions. Current timing and root-cause reports remain evidence, not acceptance of this future design.


### Implement complete simplification checklist (2026-10-14)
User explicitly authorizes completion of all eight TODO items, including replacement/cleanup and full acceptance. Preserve the baseline as offline evidence only; no compatibility fallback. Work starts in single/ from the validated repaired candidate and moves to production only after corresponding route/correctness checks, with final acceptance still requiring full performance target. No math changes.
Checklist [x] identity/lifetime [x] one authoritative storage/index [x] single geometry generation/no candidate chain [x] unified dedup/history [x] compact vector history [x] direct BSR/obsolete index removal [x] legacy/ABI/artifact cleanup and supported route integration [ ] final performance acceptance including<7ms dense. Small/full grasp acceptance passes; final timing/traffic evidence follows below.
Design is updated before implementation: one exact open-addressed key entry per current contact, first insertion writes bitwise-canonical geometry, duplicate producers update only deterministic geometric support/history ownership. Existing producer kernel boundaries ensure visibility. No linked candidate rows, no lock, no CUB sort manager or extra global pass. Necessary storage allocator and BSR adjacency are not duplicate physical identities. Physical-key transitions preserve the already-verified lifetime semantics.

Current single-record implementation evidence: ordinary identity/history/operator audit passes15refreshes,1680unique contacts,1493survivor checks and20feature transitions; capsule passes15refreshes,395unique contacts,261survivors and98transitions before compact-row change. Full raw-candidate chain is removed. Current keys live only in open-addressed index; raw array removed, aligned geometry12/24floats and existing occupied-position output list. Retained unchanged support no longer written back. Explicit16-byte packet access replaces source vector loops which TileLang scalarized. Ordinary audit passes after packet change. Frozen dense fixture9.759744ms,14726contacts, replay checks passed (bench-single-packets.log); previous unique-chain variant10.104832ms. These are intermediate single runs, not final comparison/7ms acceptance. Native/soft route integration, duplicate geometry elimination and full physical tests remain open.

Integration progress: removed old slot Table/TableEntries from TileLang views, Python storage and BSR C/ctypes ABI; deleted inactive resident contact manager and legacy slot geometry producer. Soft and rigid BSR now bind the same response owner, native physical producer combines VT/EE discovery plus same unique publisher with no net added producer/publication launch. A stale BSR binary initially caused CUDA700 after ABI deletion; rebuilding live_assemble and analytic counterpart corrected it and ordinary audit again passes20transitions. Native prediction old history buffers/lookup removed in source; replaced with only DAT membership clear/scatter, pending full build/tests. Clear is changed to previous occupied entries at existing boundary; immutable Control[1] drives enumeration while current count resets. Mesh nearest-feature classification now precedes final distance/normal construction, deleting stage_response mesh recomputation; analytical second evaluation remains open. Full build caught missing runtime cap in refresh scan after its sole cap-shaped table argument was removed; corrected explicit scalar binding. All these later changes still require validation.

Compiled packet verification: extract the embedded CUDA ELF from the exported module (including section AND program headers), then cuobjdump SASS. Ordinary fused publisher has4 LDG.E.128 and7 STG.E.128 instructions, consistent with two geometry packets, two history packets and existing packed BSR stores. Evidence publisher-packets.sass; this establishes emitted wide access, not a hardware traffic measurement. An initial extractor omitted trailing program headers and produced an invalid ELF; corrected before reporting instructions.

Production adoption and cleanup progress: one unified path is installed in src; old slot table/occupied table, native old-history buffers, raw response chains, resident-refresh implementation/hook, and unused hash helper are deleted. Old clear/dedup compile-time alternative is removed, leaving301 exact inventory variants. Artifact cleanup keeps all manifest-referenced kernels AND runtime libraries; initial cleanup accidentally omitted four runtime libraries, caught immediately by compiler-free loader validation and corrected. Frozen-source/reference validation confirms production matched the saved fast baseline before adoption; unrelated dirty changes are preserved. Earlier pre_repair/unified packages are removed after source patches/hashes and kernel manifests were preserved, leaving baseline only as offline reference.

Production tests passed: uniqueness/lifetime/operator, native1/2world and soft BSR replay, corner-index1/8world capacity transitions,12epoch BSR support/reuse, area-off/on8world frozen-publication, RF/noRF operator and invalid-capacity/nonfinite gates, independent rigid matrix/force oracle,44-decay episode lifecycle1/8world,128Schur/Coulomb cases,8separate rigid analytic pair lifetime checks. Mesh/sphere/capsule direct producer-to-canonical geometry comparison:9948/207/207 candidates,6552/57/54 duplicate comparisons; bitwise duplicates and zero canonical oracle difference. The lifecycle test only reports unique records; duplicate geometry proof belongs to the pre-dedup geometry test, not the already-unique index.

An extended pre-existing outer-gate test creates many simulations in one process then fails CUDA conditional capture (401/unjoined work) in its final concurrent case. A fresh-process4world concurrent gated capture passes for BOTH baseline and new production snapshot. All contact-related scalar gate/units and fixed-vs-gated comparisons pass before this failure. This is a distinct optional-gate/stream-lifetime investigation, not evidence of a contact regression; do not silently report the combined test as passed. No stream scheduler change was made under this contact task.

### 统一身份生产接入：最终状态与验收（2026-10-14）

前7项实现/清理完成，已接入生产。第8项的正确性与测量完成，**密集帧<7ms未达标，保持open**。没有删接触、减少20×5/RF预算或改变DAT数学。生产AOT301条唯一变体，原BSR+burst保留；没有旧管理器选择开关。

以下为同一物理快照144/1200，重复恢复历史；事件计时64次、丢弃前8次。旧快版为本任务开始时保存的baseline，不拿稀疏6ms阶段代替密集帧对照。桌面GPU未锁频、未强制刷新缓存。

| 整帧 | 旧快版 | 生产版 |
| --- | ---: | ---: |
| 稀疏 CUDA event | 5.451 ms | 5.545 ms |
| 密集 CUDA event | 10.128 ms | 9.760 ms |

下表是Nsight Systems逐kernel中位数之和，包括20轮；与CUDA event不同，不能把两种总数混用。所有版本每帧1186个kernel节点，无新增串行阶段。

| 环节 | 稀疏旧/新 ms | 密集旧/新 ms |
| --- | ---: | ---: |
| 索引清理 | 0.038/0.035 | 0.038/0.095 |
| 持续接触几何/身份插入 | 0.075/0.089 | 0.214/0.282 |
| 新候选几何/身份插入 | 0.090/0.072 | 0.249/0.233 |
| 持续接触历史/响应直接发布 | 0.122/0.096 | 0.941/0.711 |
| 出生及退役 | 0.068/0.078 | 0.143/0.148 |
| 接触支撑索引 | 0.311/0.382 | 0.743/0.658 |
| endpoint历史更新 | 0.048/0.045 | 0.333/0.219 |
| 接触数值装配 | 0.324/0.328 | 1.475/1.443 |
| BSR PCG | 0.625/0.606 | 1.059/1.057 |

最后一轮生产VT/EE查询数：稀疏32/146，密集3309/22603；live接触43/14726。旧快版live为43/14724，两条差异来自明确授权的精确特征身份替代旧浮点近似分组，不是覆盖删减。此为最后一轮计数，不冒充全帧累计候选。

硬件计数由NCU app-range采集完整一帧、四次应用重放完成所需计数；恢复拷贝不在范围内。L2单位为十进制MB，32bytes/sector。硬件计数器下的事件时间不作性能依据。

| 整帧硬件流量 | 稀疏旧/新 | 密集旧/新 |
| --- | ---: | ---: |
| L2总 MB | 502.048/506.508 | 2676.668/2261.447 |
| DRAM MB | 35.379/24.554 | 133.282/106.207 |
| global load请求 | 10279305/10496590 | 25721473/24637160 |
| global store请求 | 1648090/1668612 | 4279636/3742713 |
| L1 global load sectors | 37269669/37857717 | 154338869/146660759 |
| L1 global store sectors | 7511700/7477804 | 36504703/33592764 |
| local load sectors | 302632/289143 | 3312644/1100750 |
| local store sectors | 132849/117731 | 3460028/1419118 |

密集L2减少15.5%，global读取请求只减少约4.2%；没有证据支持“带宽已打满”或把减少字节等同于等比例提速。DRAM随缓存状态波动：前一版重复样本120.87MB，最终106.21MB；不把20.3%的单次下降当作稳定下界。稀疏L2反而约+0.9%，时间约+0.09ms，明确记录为回退。

实际保留下来的成本：开放寻址的精确64位插入/碰撞协调、完整支撑重新分类、寿命来源选择、必要BSR邻接。删除了候选链和浮点响应比较，但上述真实工作不能由“有ID”自动消失。持续几何比旧版+0.068ms，清理仍+0.057ms；历史/发布/支撑收益被部分抵消。清理已使用64位写，相比初版0.139ms降到0.095ms。整套接触管理2.660→2.345ms；其余kernel仍累计7.491ms。即把此次接触管理耗时假设为零，当前其他代码的测量和仍超过7ms；这不是全引擎无法继续优化的证明，而是不能将7ms目标宣称由本次身份简化完成。

资源：普通生产几何94→56寄存器/线程，持续几何89→76，发布128→114；这些kernel静态shared均为0。完整帧local load/store sectors大幅下降，不能据NSYS localMemoryPerThread字段为0推断全帧无spill。发布SASS有4条LDG.E.128、7条STG.E.128，确认几何/历史向量访问实际发出。

完整生产普通/近胶囊/远胶囊各1260帧均通过，无提前脱手、诊断全零；分别与已测候选逐位一致。远胶囊的1681个布顶点、原10个刚体和控制序列与普通版逐位一致。普通第二抓取最大相对漂移8.47mm；近胶囊20.05mm，均小于对应26.16mm抓取patch直径。保持原控制器第601帧根据当前布规划第二次抓取。

证据目录：`results/contact-unified-chain-20261013/`。主要文件：`production-final-{ordinary,mixed,far}/`、`bench-{baseline,single}-adopted.log`、`adopted-cost-single-stage-times.json`、`final-cost-baseline-stage-times.json`、`adopted-traffic.json`、`final-resources.json`、`production-source-audit.json`、`adoption.json`。未完成项不得从清单消失。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| contact-full-replacement | completed | 统一身份/紧凑历史替代并删除旧管理链 | 上述代码、ABI、几何/生命周期/算子/三组完整轨迹 | 已接入生产 | done | y |
| contact-dense-7ms | performance | 密集9.76ms，未达<7ms；稀疏5.54ms略慢于旧5.45ms | matched event、逐阶段及硬件计数 | 保持为未完成性能目标；不能用流量下降代替速度验收 | open | y |
| outer-gate-stream-lifetime | separate | 多个存活仿真实例后可复现CUDA401/unjoined capture；新旧独立进程4world通过 | combined outer-gate failure和baseline/single fresh-process logs | 独立调查CUDA/Torch stream复用；本次不更改调度器 | open | |

Final verification follow-up: standalone outer-gate suite passes when its concurrent capture case is isolated in a fresh process; the combined-simulation CUDA capture ticket remains open. Compiler-free301-kernel library verification passes all included contact action, exhaustive BVH, material, plane-DAT and joint oracles with zero compiler imports/subprocesses. Area quadrature/plane-force oracles pass. Deleted old bucket-equivalence/primitive-key tests are replaced by pre-dedup canonical geometry and actual lifecycle tests; their original sources remain offline evidence.

Final tests: exact identity-index collision fixture passes1/8/9 unique keys at capacity8,32duplicate producers per key,8shuffled replays each, full32-bit carrier minimization and explicit overflow failure. DAT bookkeeping passes W1/N129,W8/N129,W8/N2025 bitwise initialize/accept/clear with compiler imports/subprocesses forbidden. Cleared carrier words are all-one integer sentinels in float storage; the oracle compares bytes rather than treating those intentional NaN bit patterns as unequal. Geometry identity test passes again on final production. Current birth publication still hands off two key words through the existing output ABI until slot allocation (8 bytes/birth each direction); this is documented and counted, not a second identity lookup or per-candidate mirror.

### 覆写、mask 与阶段融合可行性复核（2026-10-14）

用户请求：判断能否覆写代替清理、mask 代替退役，以及融合成几个大块。本轮为设计核查，无生产改动或新性能实测。

- [x] 核查清理实际写入：`tile_contact_slots.py:630` 同时负责索引哨兵、计数、Degrees/Cursor、DAT mask 和 H；0.095ms 不是纯哈希清理时间。
- [x] 核查退役：生产 BSR 的 `burst/bsr/contact_index.cuh:contact_retire` 已仅使旧 corner/rank 失效并归还 free slot，不清空历史。仅保留 mask 会把回收或过滤移到出生/消费端，slot 重用还需要防止旧邻接指向新接触。
- [x] 核查融合依赖：生产者全部结束后才能确定唯一历史来源；发布结束后 Seen 才完整；退役必须完成才能从完整 free list 分配；角点计数完成后才可前缀和、散射、排序。减少 launch 不自动消除这些依赖。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| contact-last-use-clear | completed | 已取消下一轮占用表清理遍历，改为最后使用复位 | 下方无 cooperative 实施及 results/contact-last-use-20261014/summary.json | 已实现并验证；相关三项密集净省0.0415ms，7ms目标仍open | done | y |
| contact-mask-retirement | proposal | 退役本来不清历史；单独 mask 不能安全替代 slot 回收和旧邻接失效 | contact_retire；allocate_slot；contact_support_order | 优先融合既有失效/回收工作，避免把无效项长期带入每次 PCG；不要另建 generation 索引而宣称零成本 | open | |
| contact-fusion-boundaries | proposal | 单 kernel 普通 block 同步不能完成跨 block 的生产、归并、回收和前缀依赖 | retained_dat/owner.py refresh；contact_index.cuh | 同数据的局部工作直接融合；大范围 cooperative 合并须保留 grid 同步并核算驻留/寄存器、流量和真实省掉的遍历。尚未证明能压到固定数量 kernel | open | |

Epoch 懒初始化可免索引预清理，但需要原子占有/初始化可见性协议：64位身份已占完整 key，额外轮次与 owner/carrier 不能靠普通覆写安全发布。它可能将唯一条目清理成本转成每次候选探测成本，尚不能宣称更快。最后使用时清理也必须覆盖出生、持续、reset/图恢复及失败状态；以上仅为待验证方案。

### 无 cooperative 的最后使用复用实施（2026-10-14）

用户授权：“那就不要cooperative kernel 或者只要block内同步.只做这些优化”。

- [x] 索引 key/owner/carrier 在发布最后一次使用后复位，删除下一轮占用表清理遍历。
- [x] 利用 free slot 的 rank 已失效不变量，删除出生重复初始化；不增加 mask/generation 索引。
- [x] 核查退役可融合性；保持必要生产/发布、退役/出生边界，不新增 kernel、全局同步或缓冲。
- [x] 验证碰撞、出生/退役/改键、空接触、图重放、普通及解析接触；稀疏/密集匹配时间及流量对照。性能提升很小，不关闭7ms目标。

修改前完整包保存于 results/contact-last-use-20261014/before/vertex_lab。读取 contact-storage、contact-unified-chain-design、nonlocal-pipeline 与接触数学；此变更只调整暂存寿命，不改接触力律/历史规则。

实施核查：只改 tile_contact_geometry.py / tile_contact_slots.py 两个生产源文件。最后使用复位删除下一轮占用表读取；birth 复用已有失效 rank。出生阶段顺手归零占用计数，保证跳过轮首 clear 的原生 prepared 路径也完整结束暂存寿命。首轮原生回归暴露计数未复位的问题，修正后原生1/2world及BSR图重放全部通过；没有新增 kernel 或同步。

实测尝试把复位提前到读完 key/owner 后，需要显式保存值，发布寄存器从后置版112增至118，密集发布约0.783→0.785ms，无收益，已撤回。保留后置最后使用版本，原版发布114寄存器，最终112；birth128→121，clear61→46；静态shared均为0。

注意：旧 clear0.096ms包含既有顶点工作区重置，最终仍保留约0.030ms；移入发布的复位写入仍存在，不是删除了所有清理成本。必要退役/出生边界不合并，原因是出生必须看到完整回收结果；mask-only也不能替代旧邻接失效。在无跨block同步限制下没有另建代次或回收队列来规避依赖。

最终再将仅遍历顶点的 clear launch 限制到覆盖顶点所需 block 数，Franka128→16；保留原stride，当n大于jobs×tile时仍完整循环，无新增同步。最终逐kernel中位数合计（20轮，来源 stages-before / grid-after；不冒充整帧event差）：

| 环节 | 稀疏旧/新 ms | 密集旧/新 ms |
| --- | ---: | ---: |
| clear | 0.035392/0.021983 | 0.095904/0.022174 |
| survivor发布 | 0.096546/0.097281 | 0.721354/0.756200 |
| birth发布 | 0.047233/0.047808 | 0.108226/0.105603 |
| 三项合计 | 0.179171/0.167072 | 0.925484/0.883977 |

净省稀疏0.012099ms、密集0.041507ms。所有kernel节点仍为1186；没有将启动数下降冒充优化。当前整帧交替AB配对40组：稀疏独立中位数5.535744/5.532672ms，配对差中位数-0.003072ms；密集10.609664/10.524160ms，配对差中位数-0.210944ms。密集配对差与单侧中位数相减不同，且之前同一主体优化的配对差仅-0.008192ms，存在明显桌面GPU/调度波动；不能用单轮event宣称稳定0.21ms收益。保守结论只确认相关分项小幅减少，未解决密集帧整体overhead或7ms目标。

主体优化硬件流量（缩小clear block之前，最终相同复位/发布实现）：密集L2 2250.503136→2240.461504MB（-0.4462%）；global读请求24661244→24645022（-0.0658%），写请求3742336→3741345（-0.0265%）。NCU app-range，两次应用重放，无锁频或强制刷新缓存。普通用户计数器权限被驱动拒绝，使用用户此前明确提供的sudo授权运行采集；没有修改驱动设置。计数器下38–44ms等event数据不作性能依据。

校验：原生1/2world、BSR图重放8帧×2恢复通过；普通/胶囊15次刷新，20/98次改键历史oracle通过；8world普通/解析×area开关冻结响应oracle通过；8world解析对寿命及44次衰减/128个力与Schur分支通过；DAT bookkeeping W1/8、N129/2025逐字节通过。三个1260帧实际demo轨迹（后置复位版 ordinary/mixed/far）位置、姿态、控制均与修改前production-final逐位一致。最后仅缩小clear grid之后，稀疏/密集快照前后逐位一致，多路径图重放、DAT测试与301条预编译库测试再次通过（compiler imports=0, subprocesses=0）。

证据：results/contact-last-use-20261014/summary.json、grid-after-stage-times.json、stages-before-stage-times.json、paired-{144,1200}.json、traffic.json、trajectory-equality.json、各测试日志。前移复位失败尝试有单独日志，未留生产开关。生产仅改两个源文件；删除无引用构建产物，保留修改前离线包用于对照。无cooperative kernel，无新增block/grid同步，无新mask/epoch索引，无新增缓冲。退役保持原失效/回收逻辑，未声称融合完成。

### 后续冗余数据往来审阅（2026-10-14）

用户请求：还有什么冗余或者不好的数据往来。本轮只审阅，不改生产实现。

- [x] 沿几何、发布、支撑索引、BSR装配核查实际读写及消费者。
- [x] 区分确定存在的重复工作、必要数据传递和未量化的节省空间；约束仍为无cooperative、无新增跨block同步。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| bsr-symbolic-repeat | performance | live_assemble每轮无条件重建rowptr、columns、refs及material destinations；接触支撑不变时这些结果仍相同 | burst/bsr/live.cu:214-224；grid-after密集live_prefix0.0712、live_columns0.1567、live_refs0.1204、live_material_dest0.0684ms | 结构未变时复用现有表；已有接触dirty可作保守判断，不能把身份变化直接等同矩阵结构变化；不新增索引 | done | y：做134先；实现与验证见下文 |
| support-global-dirty | performance | 一个出生/退役/改键即可置全场dirty，使静态材料位图重建、全部接触重发支撑；未变化的顶点邻接仍复制到另一缓冲并重写rank | results/contact-dynamic-rows-20261014/summary.json、row-updates-1200.json、完整抓取逐位一致；结构维护0.952→0.789ms | 已落实稳定行地址、局部合并和关联转置引用更新，保留小型顶点元数据扫描及20个rigid行；不再全局搬移邻接或重建全部BSR列 | done | y；不要增加额外成本；把动态更新落实 |
| contact-birth-key-handoff | redundancy | 新生key从唯一索引写到pending Keys，出生再读到slot；源index在出生结束前仍有效 | tile_contact_geometry.py:136-144；tile_contact_slots.py:allocate_slot/birth_slots | 出生直接读其已知source的唯一key，删除中转写入；不是新增lookup | done | y：做134先；实现与验证见下文 |
| contact-bsr-color-mask | redundancy | 出生/改键仍读particle_colors并写ColorMask；BSR直发路径不读取这个mask，唯一读取者为独立slot_response_program | tile_contact_slots.py:165-174,881；tile_contact_geometry.py:73-84；burst/live.py:initialize及dual_state_local_pcg.py:refresh | 在已存在的直发接口内去掉不被消费的着色工作，保持原生响应接口真实需要的mask；先验证area/fallback使用边界 | done | y：做134先；实现与验证见下文 |
| contact-packet-padding-store | redundancy | 每次发布80B packet显式写零最后12B，当前所有数值消费者仅读前17个word | tile_contact_slots.py:242-247,773-777；burst/bsr/live.cu:93-104及common/assemble.cuh消费者 | 保持80B对齐stride，尝试只写有效68B；标量尾store可能不减少sector，须测，不承诺12B逻辑减少等于L2节省 | open | |

上述0.417ms是四项BSR结构工作的完整分项时间，不是可全部删掉的冗余时间；0.659ms同样包含必要支撑工作。未测密集帧中结构不变的轮次占比。本轮没有新增性能测量。权重与ID既供冻结装配也供endpoint/几何寿命，不能把Slot数据和packed输入直接当作可整份删除的镜像。32B历史中的法向在endpoint未变化但向量写可比零散部分写更高效，也不把它列作确定收益。

### 2026-10-14：实施审阅项1、3、4

用户授权：“做134先。2先不做”。
- [x] 1：支撑未变时复用BSR rowptr、columns、refs、material destinations；保留每轮数值装配。
- [x] 3：出生直接读取已有source对应的唯一ID，删除pending key中转。
- [x] 4：单颜色BSR不生成或读取颜色mask；保持多颜色VBD与面积路径正确。
- [x] 同输入稀疏/密集计时、出生/退役/复用和图重放验证；记录真实收益。

第2项全局dirty/支撑维护和第5项packet padding不改。禁止新增cooperative、跨block同步、索引或缓冲。相关契约：contact-storage、contact-unified-chain-design、local-only-pcg、resident-burst-experiment；不改数学定义。修改前完整包保存于results/contact-reuse-134-20261014/before。

落实：生产改动限定在burst/bsr/live.cu、burst/live.py、tile_contact_slots.py、tile_contact_geometry.py。四个symbolic kernel读取既有Control，仅在dirty或初始epoch执行结构工作；prefix在复用时仍检查容量。没有新增kernel、buffer、索引或同步，数值工作每轮执行。出生直接读source索引中的key，删除46行无人调用的旧出生几何搬运及可选fallback。BSR直发编译时去掉mask；单颜色独立响应也不再读mask，多颜色VBD保留它。共享stage函数ABI的InputKeys参数不产生读写；其底层buffer仍有DAT消费者，没有删除DAT存储。

最终标量guard版本同输入分项（11次图重放，各kernel节点取中位数后相加，ms/帧，20x5 RF）：

| 项目 | 稀疏修改前 | 稀疏修改后 | 密集修改前 | 密集修改后 |
| --- | ---: | ---: | ---: | ---: |
| BSR结构四项 | 0.394217 | 0.332516 | 0.415849 | 0.435107 |
| 持续发布 | 0.097856 | 0.096768 | 0.765455 | 0.748484 |
| 出生发布 | 0.047905 | 0.045696 | 0.105600 | 0.099424 |
| 上述合计 | 0.539978 | 0.474980 | 1.286904 | 1.283015 |
| 全帧kernel时间和 | 5.618278 | 5.555307 | 9.775057 | 9.795725 |

上表最终值以summary.json和grid-after-stage-times.json为准（最终after来自grid-after.3/.4.sqlite；.1/.2是中间版本）。未变轮次：稀疏6/20，密集0/20。dense每轮dirty，所以多出检查而没有跳过重建：四项合计增加0.0193ms；发布/出生节省0.0231ms，净收益仅0.0039ms。不能将完整0.416ms当成可省时间，也未通过逐行差分识别dirty下的局部不变结构；那属于暂不做的第2项。

无profiler独立进程ABBA，四次（before、after、after、before）稀疏中位5.5342、5.4774、5.4610、5.5316ms；密集中位9.7014、9.6993、9.7270、9.9108ms，后一个baseline出现系统波动。不声称密集显著变快；仍约9.7ms，7ms未达。

NCU dense app-range：L2 2247.537→2255.408MB（+0.350%），global load requests 24652311→24948115（+1.200%），store requests 3742175→3740834（−0.0358%）。新增结构检查抵消了少量出生/颜色读写删除。尝试对Control向量读取进一步减请求，实测L2变2259.014MB、load requests25190021，未改善，已撤回；无额外生产开关。上述计数包括全帧，相应原因来自kernel新增读路径，不能把全帧每个sector变化都归到某一指令。

资源：prefix寄存器29→31，其余columns25、refs18、material_dest15不变；四项均无spill。graph节点仍1186，不增加串行边界。

验证：check_contact_sources以破坏clean轮次的degree/bit输入验证确实跳过结构访问，并与强制重建逐位比较完整矩阵、逆和RHS；12轮包含出生、退役、同槽复用、空集合。check_bsr_only RF开/关参考误差9.0e-8/9.7e-8，容量/非有限拒绝、8个纯刚体世界及eager/graph一致。check_contact_publication覆盖ordinary/analytic×area on/off、8世界，验证mask始终零且独立单色响应仍正确；旧oracle仅在测试里提供全1mask。identity/capsule改键历史、native1/2world与BSR图重放、primitive episode、DAT W8 N129/N2025、301条预编译库检查均通过，运行时compiler imports=0/subprocesses=0。ordinary/mixed/far完整1260帧的q、pose、控制量均与此前production-final逐位一致，无提前脱手，诊断为0。

测试修正：BSR C接口增加Control参数后，容量故障注入的负索引由-3改-4，原测试误写pointer所致misaligned已解决；不是生产访问错误。来源测试matrix返回三元组、mask的UInt32 any不支持、local kernel为tuple三处测试调用错误也已修正并通过。最终控制读取试验撤回后，重跑来源和冻结稀疏/密集，结果逐位一致。

证据目录：results/contact-reuse-134-20261014；summary.json、traffic.json、events-abba.json、trajectory-equality.json、implementation.diff和所有test-*.log。第2项support-global-dirty和第5项padding ticket保持open，未修改。

### 2026-10-14：区分密集帧dirty的来源

用户问：“改键什么意思，密集帧改变是这个么”。本轮只诊断，不改生产。
- [x] 说明改键的实际定义；区分身份变化和物理接触新生。
- [x] 同一密集frame1200、20轮分别统计出生、改键、退役及真实BSR连接变化；不得由dirty推断全部都是改键。
- [x] 保存逐轮原始数据，核对计数守恒和冻结输出。

只在离线诊断脚本挂接实际retained batch的publish、retire、support边界；无生产kernel改动。统一身份改键定义为持续历史owner的旧feature pair与当前feature pair不同，仍沿用同一slot并按原规则运输历史。统计retire前Seen==-epoch的项为改键，其余未命中旧项为退役（可包含合并失去owner，而非必然物理分离）。Control[2]为出生；每轮验证previous−retired+births=current。

frame1200、20轮：出生累计680次、退役358次、改键228次。出生与退役均20/20轮非零；改键19/20轮非零。第18轮出生4、退役6、改键0，依然dirty。末轮出生3、退役3、改键4，实际BSR连接仅6行、6条有向连接变化，仍全局重建。全20轮都有真实BSR位图连接变化；因此“dirty误报整张结构完全未变”不适用于这个快照，问题是局部变化扩大成全局工作。首轮改变347行，随后125、88、85、84、35、32、38、16、27、21、16、28、7、2、11、18、7、4、6行。

改键类型：V-E→V-F95、V-F→V-E67、E-E→V-E31、V-E→E-E29、V-E→V-V3、V-V→V-E3，均确实改变该接触角点ID。这里是20轮累计事件次数，不是同时存在的接触数。诊断最终q和body pose与计时图重放逐位相同。逐轮证据：results/contact-reuse-134-20261014/dirty-causes-1200.json、dirty-causes.log、diagnose-dirty.py。

### 2026-10-14：持久化与槽位变动原因

用户问：既有接触持久化为何仍频繁出生/退役。只诊断。
- [x] 区分episode过期与持续候选归并导致的槽位释放；检查出生是否重复已有ID。
- [x] 保持原20轮快照与输出一致，说明累计事件和保留比例，不修改持久化规则。

同一frame1200、20轮诊断结果：358次retire中，2次为episode<0.01且距离未续期，356次为仍满足持续条件、已参与唯一索引却未被选为owner的多余slot。普通mesh状态不会走analytic invalid分支；无容量错误。分类读取的是persistent及fresh生产完成、publish之前的episode，近距离续期已生效，不能用上一轮episode误判。

228次获选owner改键仍继承同slot历史。旧slot累计293905/294263=99.8783%保留（20轮加权比例），并非大批历史每轮清零。680次出生仅表示没有当前持续owner的新记录，不能等同680个全新物理接触。其中21次birth key在上一轮live key集合中已经存在：20次旧slot本轮改键并把历史带到另一key，1次旧slot被其他owner合并；旧key被fresh生产者再检出后按出生初始化。其余659次只是本轮新增ID，未证明它们在更早轮次从未存在。

最终q、pose与计时图重放逐位相同。证据：results/contact-reuse-134-20261014/persistence-causes-1200.json、persistence-causes.log、diagnose-persistence.py。结论限定：当前dense每轮dirty主要是局部身份变化及合并/新ID，而非episode频繁过期。不能因此宣称不存在不必要的身份来回或历史冷启动。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| contact-existing-key-rebirth | review | 上一轮已live的ID在本轮失去持续owner又被fresh检出，21次按出生重新初始化；其中20次旧slot带历史改到另一key，1次被合并。当前carrier连续性规则允许此现象，尚未判断是否造成不必要历史损失 | persistence-causes-1200.json；stage_response owner选择、persistent_contact最近特征刷新、publish_response新生判断 | 后续若用户授权，再区分正常特征分裂与身份往返造成的多余冷启动；不得直接复制历史或修改物理语义 | open | |

### 2026-10-14：局部接触支撑重建

用户授权“做”：只重建受影响行支撑，复用未变行结果，保留必要偏移、搬移与引用更新。继续禁止新增cooperative/grid同步、kernel或额外索引buffer，不改持久化/力律/DAT/RF。
- [x] 根据追加约束，soft支撑局部重建，覆盖出生、退役、改键、同数量替换；body保留原更新，撤掉额外变化扫描。
- [x] 保留未变soft行位图及degree；仅新生/改键散射新增角点，含body项发射rigid行支撑。
- [x] 原BSR矩阵/响应、图重放及抓取回归。
- [x] 同冻结稀疏/密集计时与L2计数，以完整四阶段成本判定收益。

修改前包：results/contact-local-support-20261014/before。契约：contact-storage、contact-unified-chain-design、local-only-pcg；数学不变。

用户追加约束：“不要增加额外成本”。因此撤掉soft独立扫描，变化判定复用order已有birth数与区间长度；撤掉新加的body代理/旧角点变化扫描，body20行保留原更新方式。这意味着本轮局部复用针对soft行，不能声称body行也局部更新。以完整支撑链路和全帧L2、耗时验收，新增block内资源计入测试；无新增stage/buffer。

最终实现只改生产contact_index.cuh。soft变更判定直接复用既有cursor和新旧区间长度；同数量替换有birth，因此不会遗漏。changed行在原order block内复用刚合并的完整邻接，shared OR合并位图后覆写；clean行不读材料拓扑、不重建位图、不重算degree。emit一次加载四个ID，未变all-soft项跳过，仅含body项重发rigid支撑。保持原四个边界及所有紧凑数组地址维护。没有新的变化扫描、全局分配、索引、kernel或cooperative/grid同步。

最终NSYS：11次图重放，逐节点中位数求和，ms/帧，RF20×5：

| 项目 | 稀疏前 | 稀疏后 | 密集前 | 密集后 |
| --- | ---: | ---: | ---: | ---: |
| reset | 0.104063 | 0.074560 | 0.126590 | 0.085599 |
| counts | 0.064447 | 0.064096 | 0.083137 | 0.083360 |
| emit | 0.093697 | 0.073058 | 0.240354 | 0.089473 |
| order | 0.118145 | 0.117791 | 0.206658 | 0.258308 |
| 四项合计 | 0.380352 | 0.329505 | 0.656739 | 0.516740 |
| 全帧kernel和 | 5.553244 | 5.493476 | 9.776107 | 9.679548 |

order密集增加0.05165ms，reset/emit节省0.19187ms；整条支撑链路净省0.140ms（21.3%）。这是局部重建工作转入现有order后计算的净收益，不能只报emit下降。无profiler独立进程ABBA，稀疏5.4595、5.4395、5.4339、5.4968ms；密集9.7352、9.6102、9.5995、9.7526ms。密集前后两次中位数平均9.7439→9.6049ms，约省0.139ms；未达7ms。

NCU dense app-range全帧L2：2247.856→2119.126MB，减少128.730MB（5.73%）；global load请求24905120→25347020（增加1.77%），store请求3741996→3649224（减少2.48%）。changed行会重新加载其接触ID，不能声称每类请求都减少；全局位图重置/支撑原子写减少后的净L2和耗时均下降。NCU计数器运行时间不用作计时。

资源：reset21、counts29、order40寄存器/线程不变；emit39→42。order静态shared704B不变，新增动态shared为words×4，Franka为216B/block；只增加block内同步。emit原有32B栈不变，四个kernel均无spill。图节点1186不变。无新增全局数据副本。这是有界的局部资源代价，不能描述成任何指令或资源都零增加。

验证：check_contact_sources的12epoch精确角点/位图测试覆盖出生、改键、同数量替换、slot复用、退役为空；通过对clean soft行在reset/order期间暂时替换材料列的故障注入，确认位图/degree原位复用，不读取未变材料拓扑。BSR RF开/关参考相对误差9.01e-8/9.68e-8，8世界纯刚体、eager/graph一致、容量及NaN拒绝通过。发布oracle覆盖ordinary/analytic×area开关和8世界；统一身份普通/胶囊改键历史、路由、primitive episode、301条预编译覆盖通过，运行时compiler imports/subprocesses为0。初次调用check_bsr_only遗漏必选--output，修正测试命令后通过，没有生产故障。

普通/近处胶囊/远处胶囊各1260帧原fold controller完整运行，q、body pose、control均与此前production-final逐位一致；稀疏/密集冻结输出q和pose也逐位相同。数值响应、顺序、持久化语义未改。证据：results/contact-local-support-20261014的summary.json、final-after-stage-times.json、grid-before-stage-times.json、events-abba.json、traffic.json、trajectory-equality.json、implementation.diff、test-*.log。中间reset-rebuild/body-scan候选只作离线记录，生产没有开关或fallback。

剩余：support-global-dirty保持open，仅soft支撑位图和degree实现局部复用；rigid20行、连续邻接的全局搬移/rank更新、BSR前缀/columns/refs仍保留。contact-existing-key-rebirth仍open，本次没有改变历史归属。

稀疏NCU补验：L2 502.952→471.133MB（−6.33%）；load请求10543538→10825189（+2.67%），store请求1562204→1491570（−4.52%）。两种密度都减少净L2和时间，但不隐瞒读取请求增加。完整计数见traffic-sparse.json。

最终离线逐行诊断：密集20轮soft重建数为626、310、268、248、236、133、133、130、69、77、63、47、73、37、28、52、55、32、34、40（总soft1681）。末轮40行重建，其余1641行保留位图/degree；此前“真实矩阵只6行变化”是最终连接差分，40行是接触角点变动的保守影响集，不应混淆。rigid20行每dirty轮仍更新。稀疏14个dirty轮每轮重建2～6个soft行，6个clean轮不更新。该统计在原stage调用前读取既有cursor/offsets，不进入生产和计时；最终q仍逐位相同。文件final-changed-rows-{144,1200}.json和final-changed-rows.log。git diff --check通过。

### 2026-10-14：原地复用与预分配容量核对

用户问“空间不够原地复用吗”。本轮仅核对，不改生产或契约。
- [x] 区分总容量预分配与每行可用区间；确认全局更新的实际触发依赖。

live.py预分配capacity个BSR metadata条目和相应系数，两份contact source各4×cap；并非每轮向GPU申请存储。live_prefix把degree紧密前缀求和，contact_support_counts同样紧密排列角点区间并全局切换源数组；contact_support_order即使本行完全未变也复制到另一数组并重写rank。live_columns的contact-only系数引用还使用全局at×6，行搬移会连带改变引用。故主要障碍是布局/地址约定，不是尚无预分配总空间；总剩余空间不等于某行尾部有可原地扩展空间。

可提议行区间保留容量，行内有空间时局部有序覆写/压缩，未变行不搬；消费者读取有效长度而非预留容量，避免PCG扫描空洞。现有rp[row+1]同时代表本行终点和下行起点的约定需调整；局部容量不足还需有界扩容/搬移规则。未验证当前预算能覆盖所有行的余量分配与碎片，不承诺无额外元数据/分配成本或确定提速。该设计尚未实施，不能将位图复用描述成已完成稳定地址存储。

### 2026-10-14：落实动态行更新

用户授权“把动态更新落实”。保持统一身份顺序、数值公式、RF20×5、DAT和现有kernel边界；没有新cooperative阶段。使用数学算法开发流程更新存储契约后实施。
- [x] 接触邻接：行容量内原地更新，clean行不复制、不重写rank；新增/退役/改键保持统一顺序。
- [x] BSR：行区间稳定，变化行更新columns和必要转置引用；不按全局前缀移动未变行。
- [x] PCG只读取有效条目，保留压缩系数和原累加顺序；不新增全局间接索引。
- [x] 有界空间分配/回收和容量失败、图捕获/reset、矩阵及完整抓取回归。
- [x] 同输入稀疏/密集整帧、分项和L2对比；全链路净成本验收。

修改前完整包results/contact-dynamic-rows-20261014/before。相关契约contact-storage、local-only-pcg、resident-burst-experiment；数学不变。

实现进度：接触行起点保留在AllI，实际终点独立ContactEnds；旧全局source selector/交替数组逻辑已删除。ContactSources为当前唯一持久邻接，原AllI contact_inc仅暂存新生角点，原order_work服务排序及分配请求短列表。准备时从arena一半容量均分每行2次幂余量，空行保留容量；实际超过才分配新段。旧段到下一次counts才回收，避免本轮其他block复用仍待读取的旧数据。counts在原并行前缀中用warp ballot、shared计数压缩需要分配/回收的行；没有新增全局遍历或工作区。

BSR当前Franka已有1701²条metadata/系数容量，直接固定每行1701个槽位，实际end独立；未增加这部分容量，无BSR动态分配。一般接触界布局在setup计入行容量取整，使用同一行描述符和有界分配；容量/碎片失败必须诊断。columns只写结构dirty行；变化上三角行在原columns边界标记需要更新转置引用的行；material destination只更新所属dirty行。数值仍每轮全部刷新。

首版错误成本：分配warp串行检查所有行，dense counts 0.083→0.841ms，whole 9.696→10.426ms，明确拒绝。压缩请求列表、setup预留行容量后counts降到约0.15ms。PCG首版用二分把紧凑cache位置映射到不连续行，增加约0.134ms；已替换为warp连续加载一行的有效块，保留shared六系数解码和原列累加顺序，未增加全局索引。单次event dense约9.50ms，尚待最终ABBA/NSYS/NCU，不以单次结果宣称验收。

正确性补充：12epoch邻接测试已加强到中段96个合成接触集中于同一顶点，强制行扩容；验证地址在容量内不变、clean行来源/rank不变、变化后的完整排序/矩阵。独立编译实际row_arena.cuh为CPU测试，96000次随机分配释放、无重叠/对齐、耗尽拒绝及完全回收通过（首次测试include相对路径层数错误已修正）。

发现并修复graph捕获状态遗漏：runtime.enable_graph原只保存plane/contact_slot/dual_state前缀，未保存新稳定邻接及BSR结构；warmup留下的end与恢复的start冲突。现在仅将持久行、位图、引用和allocator状态加入捕获准备快照，数值scratch/系数不增加快照，帧内没有新增kernel。native1/2world及BSR1world八帧双重放路由测试已通过。普通帧手动全storage恢复的冻结bench先前未触发此问题，不能据其通过替代真实捕获测试。

最终reset改为一线程保存一个顶点元数据、一线程覆写一个刚体位图字（rigid clique为连续bit区间，直接构造掩码，无原子或同步）。Franka由1979个block变16个block，保持原kernel边界。最终reset dense0.084858→0.025983ms；本次验收以此版本为准。

最终NSYS11轮图重放，逐节点中位数求和，ms/完整RF20×5帧：

| 项目 | 稀疏前 | 稀疏后 | 密集前 | 密集后 |
| --- | ---: | ---: | ---: | ---: |
| 保存行/刚体位图reset | 0.074239 | 0.023040 | 0.084858 | 0.025983 |
| 行长度/新生暂存位置/分配counts | 0.063998 | 0.111837 | 0.082592 | 0.149851 |
| 新角点/刚体支撑emit | 0.072991 | 0.071836 | 0.090234 | 0.086845 |
| 局部排序/合并/soft位图order | 0.117403 | 0.101339 | 0.257338 | 0.193591 |
| 上述支撑维护合计 | 0.328631 | 0.308052 | 0.515022 | 0.456270 |
| BSR行区间发布 | 0.061021 | 0.061695 | 0.077120 | 0.078167 |
| columns | 0.126589 | 0.088862 | 0.163387 | 0.109757 |
| material_dest | 0.052606 | 0.032544 | 0.070910 | 0.044315 |
| refs | 0.093085 | 0.072541 | 0.125660 | 0.100573 |
| BSR结构合计 | 0.333301 | 0.255642 | 0.437077 | 0.332812 |
| 以上维护总计 | 0.661932 | 0.563694 | 0.952099 | 0.789082 |
| burst | 0.603306 | 0.672229 | 1.053592 | 1.077202 |
| 全帧kernel和 | 5.498329 | 5.451372 | 9.653803 | 9.493083 |

不隐瞒转移成本：counts密集增加0.067259ms、burst增加0.023610ms，已包含在完整链路中；维护总计净省0.163017ms，完整帧约省0.160720ms（1.66%）。不是数量级提升，7ms未达。最后ABBA四个独立进程dense9.5872、9.4285、9.4275、9.5841ms；sparse baseline5.7160/6.1107受启动/系统波动污染，而after5.3652/5.3709ms，不能用这个sparse baseline夸大收益；稀疏以同次NSYS5.4983→5.4514为准。此前ABBA（reset尚未并行化）sparse5.3975/5.4170对5.4200/5.4200，也说明不能宣称稀疏大幅提速。

dense NCU app-range全帧L2 2117.986400→1998.025952MB（−5.66%），global load请求25379515→23987999（−5.48%），store请求3649630→3041207（−16.67%）。这些是整个帧，不能将所有变化都归到单个kernel。NCU事件时间不作性能依据。

实际局部更新：frame1200所有20轮接触行迁移数均0，容量内原位处理；末轮只有40个角点邻接行更新，BSR结构60行（40soft+20rigid），转置引用相关332行，其余保留。不能说只有40行有任何工作，必须计入受影响的转置行。每轮的小型顶点长度扫描和新生暂存前缀仍存在，但不再搬移全局持久邻接/重新写全局rank/重建全部BSR列。数据见row-updates-1200.json。

资源代价：Franka持久分配净增1239642字节（约1.24MB），含接触arena扩展1048576B、行描述符/终点/reserve、131072B allocator树；BSR metadata和系数总容量不变，all-pairs分配树仅2B。一般非all-pairs场景在setup额外计入容量取整，不能把Franka零BSR扩容结论推广到全部模型。counts寄存器29→40，live_prefix31→38，refs18→20，reset21→16；order40、emit42、burst72不变。burst静态shared增加400B，动态shared83092B不变；order动态216B不变。无spill，图节点仍1186，无新增kernel或grid同步；新增block内缓存前缀同步已计时。行容量与碎片仍为有限资源，耗尽会拒绝该步，不回退全局重建。

验证补充：非all-pairs1024顶点cap3的纯材料模型、非2次幂cap300模型均通过eager/graph逐位比较；故障注入不可能行长度能触发容量拒绝并阻止solve写结果。前者关闭碰撞成员是为了隔离分配器和材料，不用于性能或覆盖结论；首次未关闭碰撞时cap3发生真实接触溢出，不能当作分配器错误。普通/解析×area on/off、RF开关、8世界、身份改键与图重放、primitive episode、301条AOT预编译检查均通过。

稀疏NCU最终：L2 472.173792→432.073984MB（−8.49%），global load请求10827144→9770667（−9.76%），store请求1491390→1172644（−21.37%）。最终冻结sparse/dense的q、pose与修改前逐位一致。最终生产源码/三个burst库/AOT manifest哈希、分项、资源、流量、逐轮更新数全部保存在results/contact-dynamic-rows-20261014/summary.json及对应原始trace、counter报告，implementation.diff只比较本轮开始备份。

最终并行reset版本重新运行ordinary/mixed/far各1260帧，q、body pose、controller三项均与production-final逐位一致，零诊断、无提前脱手。结果目录dynamic-rows-accepted-{ordinary,mixed,far}，不是中间候选的回归。扩容、容量内地址稳定、clean行来源/rank保持、矩阵/RF、原生与BSR图重放、完整物理轨迹和稀疏/密集性能/流量均通过本轮验收。support-global-dirty ticket关闭；contact-existing-key-rebirth保持open，历史归属本轮未改。没有额外生产开关、兼容回退或替代求解器。全帧仍未达到7ms。

### 2026-10-14：整理并准备提交

用户授权“就这样吧。整理文件清理，准备commit”；停止进一步性能优化，不修改生产算法或数学定义。
- [x] 清理引用已删除native执行器的失效脚本，保留离线证据。
- [x] 将动态行分配/容量验收脚本纳入正式测试，更新当前入口和交接。
- [x] 核对源码、文档、打包内容及关键回归，整理暂存区和提交说明；不执行commit。

范围包含自448c14d以来本任务累积的primitive、BSR-only、统一身份、压缩接触输入及动态行更新。results、场景资产、视频与本机预编译二进制继续忽略；历史实验合同保留其非生产身份。7ms未达和contact-existing-key-rebirth等未解决项不因清理关闭。

清理结果：删除scripts/audit_rf_switch.py、tests/motosim/check_resident_local.py、tests/motosim/check_fused_rf.py三个引用已删除模块的入口，原文件保存在results/commit-preparation-20261014/retired。动态行CPU分配器和GPU容量/graph验收迁入tests/performance/check_row_arena.cpp、check_row_capacity.py。README、交接及测试说明更新当前BSR入口，四面体抓取和6.42ms旧冻结结果标明历史适用范围。清理前最终验收摘要记录的17项源码/二进制哈希完全一致；暂存检查随后发现live.cu一处空白行含尾随空格，已删除。生产可执行代码不变，除此空白外其余16项哈希不变。

本轮验证：300个Python文件AST解析及vertex_lab绝对模块引用检查通过；96,000次CPU分配/释放通过；12epoch来源/排序/扩容测试通过；RF开关独立矩阵误差9.01e-8/9.68e-8，8world纯刚体eager/graph逐位一致；原生VBD1/2world及BSR1world的8帧双重放通过；301项预编译检查通过，运行时compiler_imports=0、subprocesses=0。新测试ruff检查、git diff --check通过。wheel构建成功，Python/CUDA/header源码无缺漏、无已删除模块残留。全长1260帧三组轨迹沿用上一节的最终验证，本轮未重复运行或声称重新测量性能。

暂存包含本任务累积源码、合同、测试与记录；results/data/二进制和临时构建产物不纳入Git。提交说明保存在results/commit-preparation-20261014/COMMIT_MESSAGE.txt。本轮仅准备，不执行commit。

用户追加“清理整个暂存区和旧版本，只保留目前最快的版本；commit信息要写详细”。
- [x] 删除旧冻结CSR/BSR、indexed、prepared assembly及其专用构建/测试入口，只保留当前生产装配/求解。
- [x] 清理不再采用的编译分支、旧产物和实验合同；保留当前数学oracle及历史测量证据。
- [x] 重建三份生产库、验收并核对代码生成/性能；完善详细提交说明。

先将burst源和旧合同保存到results/commit-preparation-20261014/retired，并更新BSR组件合同。该清理不改变求解公式或物理参数。

最终追加清理：移除整个旧burst冻结回放目录、CSR/reference/indexed owner、body-transition副本、旧symbolic planner、prepared assembly实验及失效native诊断。八份不再采用的实验合同归档到results，BSR合同删去历史路线，只描述当前动态支撑、直接响应发布和压缩矩阵。构建仅输出live_assemble、live_assemble_analytic、live_burst，删除--with-reference；删除PACKED_FACTOR_GROUP及非LIVE_BSR编译分支、未调用的旧CSR/contact/body kernel和旧导出入口。旧产物移出安装目录，wheel不再打包它们。独立VBD/MPM功能与共享数学公式保留，不把它们误作旧PCG版本删除。

GPU指令核验：用cuobjdump比较清理前后每个保留kernel的指令及控制编码。普通/解析装配分别16→14个kernel（移除旧contact_bsr_finish和body_bsr），其余14个完全相同；burst的1个kernel完全相同。sass-comparison.json保留完整符号核对。这比只看源文件哈希能直接证明清理未改变实际保留的GPU计算。

补充发现并修复两处测试布局过时：check_operator仍手工写紧凑邻接并清零稳定行起点，破坏新arena行地址；清理前库也复现完全相同的错误。测试改为通过refresh_contacts发布合成接触，并以end=start清空有效区间。check_rf_convergence仍用rp[node]/at×9定位矩阵；改为4字段行区间和ref编码的系数地址。不改oracle、容差或生产数学。普通/primitive算子、独立矩阵、RF三个近零残差用例全部通过；primitive力最大误差1.17e-7、解1.55e-7，RF最大位移误差5.59e-9。

最终重建后重跑：动态容量、12epoch邻接/排序、BSR RF开关和8world、普通/primitive刚体算子、RF近零残差、VBD/BSR图重放均通过。冻结144/1200帧q与pose与清理前逐位一致；CUDA event中位5.3581/9.4484ms，符合已有速度范围，不宣称清理另有提速。265个Python文件语法/模块引用检查、所改测试ruff、diff空白检查通过；最终wheel含全部139份Python/CUDA/header源码，burst目录仅3份生产库，无旧源码/产物残留。此前301项AOT检查仍适用，AOT未变。详细日志和包在results/commit-preparation-20261014。

最终提交涵盖完整累计改动，提交信息逐项说明删除/保留路径、动态行机制、实际收益、测试修正和未解决限制；不包含results/data、视频、预编译二进制或旧版本备份。

### 2026-10-14：第二轮源文件归并

用户要求“再清理一轮源文件，太多了”。只删除无人引用代码、归并同职责辅助模块；不改数值函数体、kernel边界、生产路径或ABI，不新建兼容转发层。
- [x] 归并几何字段、接触拓扑、张量/刚体/形状辅助函数及预编译参数绑定；删除无人使用旧布局模块。
- [x] 更新全部调用和文档，核对完整AOT输入指纹与打包源码无旧文件残留。
- [x] 运行关键回归与静态检查，记录文件减少量并提交。

归并前源码位于results/source-cleanup-20261014/before；基线提交59fa873。组件算法契约和数学不变，源码归属调整：ShapeField归fields；顶点接触特征编号归packing；primitive/convex输入合并；通用张量/刚体变换归各自math；形状运动归shape，平面几何归shape_bounds；DAT局部几何归retained_dat.tile_contact；主机BVH拓扑归morton；kernel参数绑定归aot.dispatch。

完成：生产Python/CUDA/header源文件139→124（−15，−10.8%）；14个辅助模块归并，删除无人调用的compact_local_layout.py（旧ActionLayout及lane选择函数）。没有保留空壳或新转发文件。

| 原模块 | 现归属 |
| --- | --- |
| shape_fields | fields |
| precompute_math | tile_math |
| world_pack_plan | storage_plan（PACK常量） |
| world_pack | tile_material_tables（tet prior） |
| contact_features | packing |
| contact_plan | dual_state_local_pcg |
| convex | primitive |
| spatial | morton |
| kernel_binding | aot.dispatch |
| tile_contact_point | tile_body_math |
| tile_shape_motion | tile_shape |
| tile_shape_plane | tile_shape_bounds |
| retained_dat.radius | tile_shape_bounds（local_pair_radius） |
| retained_dat.tile_runtime | retained_dat.tile_contact（pair_geometry） |

所有调用/测试import同步更新，README列出当前归属；公式、参数、kernel操作名和ABI不变。局部半径宏归shape_bounds，避免shape→DAT几何→shape_bounds的循环依赖。没有合并存在不同精度/单位语义的VBD和retained DAT几何实现。

验证：清理前源码备份和当前源码分别生成全部301个AOT操作的IR，逐字比较301/301一致；compiler policy、强制include header和所有burst CUDA/header源码也相同。原始构建指纹包含绝对include路径，直接与历史manifest比较不作为本轮等价依据；对比文件见before/*.tir、after/*.tir和ir-comparison.json。现有301项预编译库检查通过，compiler_imports/subprocesses均0；BSR独立RF/矩阵、8world、12epoch接触更新、primitive输入/保存加载/URDF、VBD/BSR图重放和primitive刚体算子通过。无需为移动Python定义重编译相同GPU代码，也未重新宣称性能收益或完整轨迹回归。

主机查询树测试发现旧SimpleNamespace fixture仍使用surface_triangles/surface_edges，而现生产接口为collision_triangles/collision_edges；仅更新fixture字段，原拓扑/排列断言不变，空树、单叶、不平衡树、分离子树、唯一边对及孤立点查询全部通过。源码语法/模块引用、相关生产文件F401/F811/F821/E402和diff空白检查通过；现有identity测试的历史E402布局未扩大修整。最终wheel准确包含124份源码/header，无已删模块残留。证据统一在results/source-cleanup-20261014。


## 2026-10-14：源码按职责分目录，PCG 统一命名

用户要求：公共/接触检测/矩阵装配/求解层/AOT 分目录；随后增加 model，模型定义、材料与对象专属实现归 model，通用流程仍按层归属。PCG 只保留当前唯一实现，移除 burst 命名及后端区分。用户明确要求暂留已禁用的 MPM–FEM 耦合。

- [x] 将源码归入 common、model、contact、assembly、solver、aot；不添加旧路径转发。
- [x] PCG 类、CUDA kernel、构建命令、库文件和计时标记统一命名；当前唯一执行实现保留。
- [x] 更新所有调用方、构建输入和打包规则，重新编译原生装配/PCG 库。
- [x] 验证全部保留 kernel IR、数值回归、纯预编译加载与安装包；检查目录迁移无数值更改。

本次不改数学与调度契约。原始源码、模块移动清单、原库及验证日志在 `results/layer-cleanup-20261014/`。历史记录中的旧路径和旧实现名称保留为当时事实，当前目录归属以 README 为准。

进一步按用户要求收拢 assembly：15 个实现文件缩为 7 个（另有包入口）。storage/compact/BSR 三份布局合为 plan；PlaneStore/CompactLocal 合为 local；接触方向缓存宏归已有 PCG 代数模块；CUDA 装配片段内联，生成的 FEM 材料实现归 model/fem_device.cuh。删除没有生产调用的 packed_header 编译实验及其专属测试。保留 CSR 形式的材料/接触邻接索引，它不是 CSR 矩阵求解器。

最终验证：301/301 AOT 生成 IR 逐字一致。重编译后的普通/解析装配与 PCG 三份 GPU 指令编码分别为21632/22448/6512个字，与原库逐字一致；只有符号与文件名变化。禁止编译器和子进程的预编译检查通过，PCG/RF/8world、12轮接触槽位更新、VBD/PCG 图重放、primitive 输入与算子通过。行分配器96000次随机检查、主机query计划、模块解析和生产源码lint通过。最终wheel准确包含122份当前Python/CUDA/header源码、三份PCG/装配库，无旧包路径或旧求解器命名。没有宣称新的性能提升。

审计发现自动迁移曾误改示例/脚本的 model.npz/robot.npz 文件名字面量；提交前已恢复，输出文件格式不变。两帧 fold 烟雾运行触发原示例 max(errors) 空列表（未进入 IK 阶段），改用覆盖 IK 的182帧检查，不为目录整理修改运动规划。历史输入profile检查的地面摩擦0.2/0.7不匹配另作基线核对，本轮不改物理配置。

182帧 fold 执行完成，error/failed_frame均null，模型/轨迹和来源哈希文件成功输出；短轨迹报告passed=false且visual_review_pending，不能当作完整折布验收。历史输入检查：当前与清理前HEAD源码均为3项中2项通过、同一test_historical_recipe因plane_friction 0.2对0.7失败；原始前后日志已保存。这是已有配置/测试预期不一致，本次保持未解决，不扩大到物理配置修订。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| CLEANUP-INPUT-01 | P2 | 历史输入测试的地面摩擦预期0.2与现有profile 0.7不同；整理前后相同 | results/layer-cleanup-20261014/input-profile-before.log、input-profile.log | 如恢复该历史输入验收，先确认基准物理参数再同步测试；不属于本次源码整理 | open | |


## 2026-10-14：展开 DAT 并清理接触源码

用户要求：删除接触目录中不再使用的代码，把 retained_dat 子目录展开，再清理一轮；延续之前保留唯一 PCG 与独立 VBD/MPM 的范围。本次只改变代码归属、删除无调用入口和合并等价辅助定义，不修改数值流程。

- [x] 审计实际生产/测试/AOT引用，删除无调用的旧DAT截断与诊断入口。
- [x] 展开 retained_dat，不保留旧导入兼容层；合并同职责的缓存、发布与小型几何辅助文件。
- [x] 更新所有调用方、预编译清单和文档；保留VBD和动态DAT的不同数值语义。
- [x] 对所有剩余kernel做整理前后IR对比，运行接触/PCG/DAT回归及打包校验。

核对依据：contact-storage、dynamic-radius-dual-local-pcg-experiment、dual-state-dat-acceptance、nonlocal-pipeline；数学与迭代/发布边界不变。源码备份、删除清单和原始验证日志保存在results/contact-cleanup-20261014。


结果：接触实现文件48→26，删除retained_dat子目录及其包入口，不保留兼容模块。主机slot/面积/响应/邻接归contact_state，VBD缓存归search，动态缓存归dat_search，owner/acceptance归dat；几何/持久化、身份/去重、邻接/prefix分别合并。相同clamp/norm/unit/diff_product/factor和pair_dirty共用定义；VBD/动态DAT不同几何与截断语义保持分开。

删除证据：旧retained parallel/final DAT在全仓库只由无调用kernel_api包装器引用；geometry_dat_program亦无调用；group_prefix_program只是无调用的group_prefix_tiles别名。同步删除4个Program注册、4个host包装器和生产selection中的旧别名。integration.publish/metrics无任何调用，不属于现双状态发布，删除这两个旧JIT诊断函数。唯一多余已安装artifact为group_prefix别名，AOT清单301→300；其余300份原生文件名、sha256完全不变。清单见removed-operations.json。

验证：最终300/300生成IR与前一提交逐字一致；预编译检查compiler_imports/subprocesses均0；12轮接触来源/slot回收、VBD W1/W2与PCG W1图重放、PCG/RF矩阵/8world、DAT计数与缓存/overflow保留、主机query计划通过。解析shape DAT为120条路径×51采样全部通过。前后各182帧fold的q、pose、control、dt逐字节相同；该短轨迹仅证明本轮无回归，不代替完整折布质量验收。更新了旧DAT测试仍从设备模块导入host factory的失效引用，直接指向现有aot绑定，不增加转发；未声称旧测试的全部历史ABI用例通过。源码、脚本、示例、测试的模块和导入符号审计无缺失，生产lint通过。

本次未修改任何物理配置、公式、预算、调度、GPU二进制或CLEANUP-INPUT-01状态。没有新性能收益声明。证据在results/contact-cleanup-20261014。

最终wheel准确包含99份当前Python/CUDA/header源码和300项AOT清单；所有源文件逐字节匹配工作区，无旧DAT包。


## 2026-10-14：统一文件命名、收拢参数及删除不可达展开

用户要求：移除 tile_ 文件名前缀，全局归并文件，删除无用代码，减少手工展开和长参数列表，优先结构体传参，保持性能。保留已授权的唯一 PCG、独立 VBD/MPM，以及暂留的禁用 MPM–FEM。

- [x] 统一命名，合并同职责小文件，直接更新调用方，不保留转发模块。
- [x] 删除被入口禁止、没有有效调用者的旧分支；消除重复展开。
- [x] 用编译期命名视图收拢宏参数；不新增 GPU 存储、访问、同步或 kernel。
- [x] 对照现有 300 项生成代码，完成数值、预编译加载与打包验证，记录数量及限制。

依据 contact-storage、nonlocal-pipeline、dual-state-dat-acceptance 与现有材料定义；本轮不变更物理公式、调度、存储布局与算法契约。原始源码/清单、模块映射和验证日志保存在 results/naming-cleanup-20261014。

结果：Python/CUDA/header 源文件99→86，总代码31639→30085行（−1554）；所有 tile_ 文件前缀移除。移除旧路径及设备模块对host factory的转发，直接更新调用者。公共world/warp、packing/snapshot/order、刚体参考几何、关节几何、材料历史、MPM sand、apply、dual state、convergence 和PCG安装按职责归并。独立VBD/MPM与暂留MPM–FEM保持原范围。

参数清理：DAT emit/scan各26→16，搜索filter23→13，刚体state24→11，persistent contact21→10，material consume21→9，host make_generic_local18→2。DatAcceptance/SearchCache/BodyStateView/RigidContacts/MaterialAssembly使用编译期命名视图；已有slots/model直接复用，避免重复传递同一指针。三种材料共享load/assemble宏，保留原分支顺序和向量宽度。手写数学中的不同精度和浮点结合顺序未为了行数改写。

删除被VBD入口禁止的旧PCG/init/action/RF与预备缓存分支及无调用的finish_action/contact_action/bending_action宏；独立elastic_action仍供膜切线oracle使用，与inverse3归公共数学。删除生产无人调用的旧Jp缓存核及其专属测试段，AOT300→298（普通/解析两份）。不删除当前接触/PCG测试。VBD native ABI54→39参数，删掉15个旧占位参数和12份占位分配；刚体initializer仍存在RF占位ABI，改绑定已有PCG存储的视图，仅构造期，无额外分配、每帧步骤或流量。6份VBD装配库离线重编译；其余292份AOT操作IR逐字一致，现有BSR/PCG二进制未变。

性能证据：六份重编译kernel反汇编，所有指令及调度控制位一致，只因参数删除改变constant参数地址偏移（映射一一对应）。寄存器分别120/82/128/102/142/100，前后完全相同，stack/local均0，静态shared相同；没有新增GPU拷贝、访存、同步或kernel。625点材料3装配，100次graph内调用、预热后20组交错计时：W1中位19.927→19.958μs，W8中位18.606→18.657μs，差异0.15%/0.28%，不能声称加速；输出逐位一致。日志及指令映射见material-timing.json、cubin-comparison.json、sass-comparison.json。

验证：预编译加载（298项，禁止compiler/subprocess）、12epoch有序角点/slot回收、BSR/RF/8world、DAT计数与overflow、query计划、primitive DAT120路径×51采样、primitive输入/刚体算子和膜切线oracle通过。Franka前后182帧q/pose/control/dt逐字节相同；该短轨迹不作为完整折布质量验收。模块/符号审计、lint、production selection和wheel校验通过：86份源码逐字匹配、298份库hash有效，无旧源码路径。

验证限制：check_contact_identity_routes的VBD W1/W2通过，PCG W1在首帧出现diagnostic[1,0,0]。独立原始源码备份也曾出现相同失败，后续另一次原始源码通过，故旧基线存在间歇性问题；未把它算作通过，也未用恢复占位分配/放宽诊断掩盖。实验记录包括原始与当前日志、逐阶段诊断；尚未定位根因，本轮不改变求解器或物理参数。10项检查9项通过，1项保留失败，见checks.json。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| CLEANUP-PCG-01 | P2 | 小型双层布PCG首帧diagnostic失败；当前复现，原始源码也间歇复现，尚未定位根因 | results/naming-cleanup-20261014/identity-before.log、identity-before-evidence.log、identity-current-evidence.log、identity-stages.log | 独立定位PCG diagnostic来源与初始存储/捕获敏感性；不改容差、不靠冗余分配掩盖 | open | |

本轮清理未解决CLEANUP-INPUT-01，未更改材料、摩擦、DT、DAT、接触历史或数值求和规则。打包前清除14份已被当前清单淘汰的原生库文件；旧证据通过硬链接保存在本次before目录，不进入安装包。


## 2026-10-14：删除过时文档

用户要求：删除过时的文档，延续当前源码整理范围。

- [x] 删除10份已撤销、已完成或依赖旧实现的实验/诊断合同：移动平面、共同运动设计实验、撞击诊断、首夹诊断、CoACD凸体基准、旧抓取回归诊断、Newton对照、响应去重诊断、滑动切向实验、trial接受消融。
- [x] 删除旧primitive交接与旧BSR恢复记录；当前入口和限制保留在README，历史版本可由Git追溯。
- [x] 删除布局合同中已移除的整块接触刷新实验及被现搜索合同替代的祖先提前终止说明；清除MotoSim说明中的失效实验命令和旧四pass结果。
- [x] 修正材料、机器人、MPM使用说明的model导入路径及fold源码选择说明；更新相对DAT测试输出的合同路径。
- [x] 核对保留文档本地链接、示例导入模块/符号、差异空白及变更范围。

保留当前算法合同、数学定义、独立VBD/MPM、用户要求暂留的MPM–FEM，以及本记录的原始测量与未解决问题。未改生产源码、物理配置、GPU产物或数值规则；唯一Python差异是测试报告中的合同路径字符串。CLEANUP-PCG-01、CLEANUP-INPUT-01及contact-existing-key-rebirth仍open，7ms目标仍未达。删除清单和静态核对结果在results/docs-cleanup-20261014；本轮仅文档及报告元数据清理，不重跑仿真或宣称性能变化。


## 2026-10-14：清理结果目录

用户要求保留Franka成功结果、综合网页的视频，并进一步限定额外MPM只保留沙袋和Franka倒水。最终保留网页及子页引用的17个视频、双Franka封口沙袋与Franka倒水2个视频，共19个；两个MPM视频已加入原综合网页。保留最新普通/近胶囊/远胶囊各1260帧完整数据、旧成功结果和20×5参考数据，保留原报告身份，不把边缘未对齐的折布报告改成passed。

结果目录由约26GiB降至258MiB。删除中间源码副本、旧编译库、性能trace、调试快照、重复渲染及未列入范围的视频。156份保留文件的内容哈希核对通过（综合网页仅新增两张MPM视频卡）；4个网页的83处本地引用有效，15个软链接有效，19个视频均通过ffprobe。生产源码及安装的AOT/PCG产物未变。当前未解决项仍open；历史细节以本记录和Git为准，已删除的原始结果不能再宣称可直接复验。
