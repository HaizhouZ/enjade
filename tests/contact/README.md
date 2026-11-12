# 当前接触测试入口

## Authorized pure-cloth FBA comparison (2026-11-13)
`run_fba_cloth.py --backend prepare|vertex|fba --output NEW [--fixture INPUT] [--young E]`:
contact-free hanging cloth; identical mesh/mass/small-strain material parameters,
native5x10 versus upstreamFBA5PD. See `docs/contracts/fba-cloth-comparison-experiment.md`.
No production algorithm changes or Franka acceptance.
`--backend fba --primal` uses the recovered GPU primal RF10 in place of the
upstream global inverse, retaining all FBA local projections and five PD rounds.
Contract: `docs/contracts/fba-primal-isolation-experiment.md`.

只测试当前生产实现：默认法切 FB、force_decay=False；AL/minmap显式可选。
未采用候选、旧Warp替代求解器、人工cap/刚度匹配/历史映射/力归零/速度替换及其启动开关已删除。
删除清单见 `docs/records/contact-test-cleanup-179.json`；旧结果保留为历史证据，不能执行其中的旧脚本。

## 生产自动回放

从仓库根目录使用 `.venv/bin/python`：

```sh
.venv/bin/python tests/contact/run_production_update.py --fb-production-batch --output results/contact-checks/NEW
```

8条刚体/布夹持轨迹，25%/80%拉力及刚体4倍压力；300帧、5 outer × 10 PCG、完整VT/EE。
5个场景与178已采用候选的冻结数据比较，3个 `disabled` 名称保留为兼容的重复控制；它们直接运行生产代码，不安装候选适配器。
记录模型、初始状态、设置及实际加载当前AOT。生产算法没有任何测试注入。
仅离线重建报告：同入口 `--fb-production-report --output COMPLETED`。
`--controlled-clamp-case` 只供批处理调用，校验batch计划与源码/AOT哈希。

## 生产组件

```sh
.venv/bin/python tests/check_fb_production.py --output build/checks/NEW
.venv/bin/python tests/check_fb_production.py --runtime --output build/checks/NEW-RUNTIME
.venv/bin/python tests/check_normal_complementarity.py
.venv/bin/python tests/check_shared_contact_response.py
.venv/bin/python tests/check_contact_work.py
```

243组冻结公式、默认/序列化、显式AL/minmap、历史运输、面积一致性和软体/6D/ABD网格及地面入口。
独立数学oracle在 `tests/fb_reference.py`，不依赖另一个求解器。
`--runtime`包含已修复的ABD解析球体对检测，并记录实际模型、初态、求解设置及加载AOT。
仿射几何组件另可运行：

```sh
.venv/bin/python tests/body/check_affine_pair_geometry.py build/checks/NEW-GEOMETRY
.venv/bin/python tests/body/check_affine_pair_runtime.py build/checks/NEW-RUNTIME
```

覆盖完整仿射球/胶囊的独立距离、支持点/运动界，以及双world的解析对、网格/软体、图捕获和reset。

## 原生场景

- `tests/contact/run_native.py --output results/contact-checks/NEW`：固定curved-split场景、当前原生算法双次重放。旧fixture缺物理厚度，当前加载会明确拒绝；须取得该fixture材料厚度并显式迁移后才能运行，不回退零厚度。
- `tests/contact/run_franka_gpu.py --output NEW [--first-grasp-only]`：恢复的原生生产Franka验证。冻结41×41模型与录制双折目标，输入SHA256检查；布料材料全厚度0.2mm固定对应碰撞半厚度0.1mm，迁移记录保留原始模型各数组及控制逐位一致；5×10、ABD、line search、joint DAT、8 passes、默认FB/no decay。默认1260帧，首抓前缀420帧；须先通过夹层。保存实际模型/初态/设置/当前AOT及完整轨迹，运行完成不等同物理验收。
- `tests/contact/run_franka_gpu.py --first-grasp-only --contact-trace --output NEW`：同原生首抓，仅在240–370帧排队GPU接触快照；离线核对与189原轨迹是否一致，不改变物理算法。
- `tests/contact/run_franka_gpu.py --state-based-second-grasp --output NEW`：第一抓记录不变，600帧后按接受布形选点/夹入建立第二抓；随后连续2秒搬运，实际手到位后松指、实际张开后抬手。选定材料覆盖仅作搬运观察，不据此停走或等待布片追上。最多2400帧，完成或明确超时停止。应用层CPU观测/IK，仅上传关节参考；物理仍为当前GPU原5×10。输出state-controller.json和实际motion.npz。
- 同入口可加 `--contact-trace --contact-trace-window BEGIN END`，只观测指定帧段两侧接触力与接受运动，不修改控制或物理。重放若分叉，按新轨迹独立分析，不嫁接到旧轨迹。
- 同入口 `--center-hold`：第一抓选择布片几何中心，沿用当前状态接近/闭合，竖直抬30cm（2s）再保持3s，不做折叠或自动松指。控制完成不等同夹持成功。
- 同入口 `--motion-only`：仅减少落盘字段，不保存逐outer的trial/anchor；q/poses/commands/linesearch及dt保留，采样与物理步进不变。
- `--contact-trace --ground-trace`：同一窗口加存布/地面的active、物理历史、柔度、深度与平面参数，只读核对吸力/摩擦；不改求解器。
- `tests/contact/run_franka_gpu.py --verify-setup`：只检查冻结输入及当前接口绑定，不步进。
- 离线视频：`.venv/bin/python scripts/render_scene.py NEW --detail 0.22 -0.16 0.15 0.4`。
- `tests/robot/check_franka.py`、`tests/robot/check_franka_prediction.py`及现有软体/刚体/地面组件测试保留。

`surface_suite.py`仅保留多接触面模型构造；`controlled_clamp.py`、`rigid_clamp.py`为生产夹持fixture。
`observation.py`、`support_observation.py`只在GPU流上排队观测，步进结束后导出。
`evidence.py`记录来源；`validation_report.py`只提供页面样式。辅助模块不作为独立实验入口。

只使用 `build/native/artifacts` 和 `build/native/pcg_artifacts`，每次用新输出目录。
不执行归档代码、不自动恢复旧AOT、不以完成运行代替物理验收。其他非接触单元测试不受此入口表限制。

## Deprecated，仅保留历史诊断

`tests/robot/check_franka_grasp.py`保留可执行，运行会明确警告；它是另一个45×45、6D模型及控制器，不是上述生产场景。不得用其183–187结果判断生产方案退化，不作为当前接触验收推荐入口。

## Authorized bulk inverse experiment (2026-11-13)
`tests/contact/run_bulk_inverse.py --mode native|block|bulk --output NEW [--frames N]`:
center-hold5×10/fullVT-EE. Native delegates unchanged; block/bulk share host RF-PCG.
Bulk directly factors current contact-free matrix; no production default change.
Contract: docs/contracts/bulk-inverse-experiment.md.
`--mode cloth-bulk` isolates the full cloth bulk inverse while retaining original
12x12 robot block inverses; full coupled contact A remains unchanged.
`tests/contact/run_direct_contact.py --output NEW [--frames N]`: user-authorized
full native contact-system sparse direct solve replacing PCG/RF, five outer,
unchanged center-hold physical model, control, line search and DAT. Experimental.

- `run_direct_touch.py`: isolated user-authorized full direct solve with bilateral
  measured finger/cloth contact gate and bounded additional controller descent;
  `--disabled` preserves the original center controller. See bulk-inverse contract.
  `--native-pcg` uses unchanged native RF-PCG with this same contact-gated
  controller for the authorized bending comparison (five outer, ten inner).

- `run_pcg_lift_outer.py --output NEW`: isolated user-authorized 5/10/20 outer
  branches from one native PCG center-grasp lift state, inner fixed at10.
  Contract: `docs/contracts/pcg-lift-outer-experiment.md`. No direct solver.

- `run_lift_direct.py --source COMPLETED223 --output NEW`: user-authorized
  complete direct solve versus native RF-PCG from223's saved grasp state; both
  five outer,120steps, unchanged physics and controller. Restored native first
  step must exactly match223 before direct runs. Contract:
  `docs/contracts/lift-direct-unloading-experiment.md`.
  Same entry `--pcg-inner 10 20 50`: fixed5outer native PCG iteration diagnostic
  from the same223 snapshot, no direct solve; baseline10 must match223.
- `run_lift_direct.py --topology-coarse --source COMPLETED223 --output NEW`:
  nativeRF10 + one fixed topology Galerkin residual correction, fiveouter;
  native/body-only/16/64 scalar graph modes from identical saved grasp state.
  Diagnostic only; contract `docs/contracts/topology-coarse-lift-experiment.md`.
  Add `--cloth-only` to omit all robot columns from the topology coarse mapping;
  native control plus cloth-only16/64, no body-only branch.
  Add `--coarse-before` for a topology coarse initial correction before native
  PCG solves the residual equation; no coarse correction after PCG.

- `run_fba_cloth.py --observe-primal`: read-only first-system capture for the
  upstream FBA control; `--primal` replaces only its global solve with recovered
  RF-PCG using the exact same PD matrix and local projection. See
  `docs/contracts/fba-primal-isolation-experiment.md`.
- `run_fba_cloth.py --backend fba --primal --bulk-low-modes 64`: isolated
  pre-PCG correction using the actual FBA bulk SPD low eigenvectors; zero disables.
  See `docs/contracts/fba-bulk-low-space-experiment.md`.
