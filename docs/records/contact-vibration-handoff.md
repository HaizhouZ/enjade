# FBA / Vertex 测试运行方法

在仓库根目录执行，使用 `.venv/bin/python`。下面的输出目录必须不存在；重跑时换新目录。
只使用 `tests/contact/README.md` 列出的入口，不运行 results 内的历史脚本。
Vertex 只加载 `build/native/artifacts` 和 `build/native/pcg_artifacts`。
布料位置使用惯性 target 初值，保留完整接触特征和原定迭代预算；以实际运行记录为准。

## FBA

需要 `/tmp/newton-pranalabs-fba`，干净版本
`0d6bb6faa7c4a8820176bccad7c26b665ca6b553`，以及 `/tmp/newton-fba-deps` 的 Warp 1.17.0。
运行器检查上游版本并记录实际依赖路径。

```sh
.venv/bin/python tests/contact/run_fba_reproduction.py --output results/contact-checks/fba-new/off
.venv/bin/python tests/contact/run_fba_reproduction.py --contact-warmstart --output results/contact-checks/fba-new/on
```

每条命令运行两次 200 帧夹层，dt=10ms、5 outer × 10 线性迭代、1 substep。
第二条只开启官方接触力 warmstart；不是更改位置初值。

## Vertex

平坦布料夹层：先运行原生 baseline 与只观测、不替换求解的 shadow，脚本检查两者轨迹逐位一致：

```sh
.venv/bin/python tests/contact/run_al_initial_reproduction.py --controls-only --output results/contact-checks/vertex-new/control
```

复现 Vertex FB 实验（使用 Vertex 接触检测、DAT 和 PCG；替换接触装配／力更新，不是原生 AL，也不是上游 FBA）：

```sh
.venv/bin/python tests/contact/run_al_initial_reproduction.py --fb-reproduce --output results/contact-checks/vertex-new/fb-1
.venv/bin/python tests/contact/run_al_initial_reproduction.py --fb-reproduce --output results/contact-checks/vertex-new/fb-2
```

每次 FB 运行 200 帧、dt=10ms、5×10、RF 开启、线搜索关闭；每条命令单独启动进程。
参考源码来自 `tests/contact/fixtures/al-fb-reference.zip`，生成的 FB 核心有哈希检查。
`run_native.py --output DIR` 是另一套 curved-split 场景，不能冒充上述平坦布料夹层的同输入对照。

另一项法向刚度迁移实验用 `run_franka_factor.py --case CASE --output DIR`。
它的 `zero/history` 不是上述 FB 复现，不得把两者结果混用：

- 先运行 `preflight`（40 帧对照与装配检查）、`sandwich`（200 帧原生／禁用／候选对照）。
- 夹层经物理验收后才运行 Franka，除非用户明确要求诊断；脚本完成不自动代表通过。
- Franka 依次运行 `native`、`disabled`，再运行需要的 `zero` 或 `history`。
- 输出使用同一新目录下的同名子目录，例如 `vertex-transfer-new/native`；全部位于 `results/contact-checks/`。
- 候选运行会检查同级 preflight/native/disabled 记录、源码/AOT 哈希和禁用对照一致性。
- Franka 固定输入在 `build/production-acceptance/franka-combined`：1260 帧、dt=1/120s、5×10、RF、ABD12、关节 DAT8、线搜索开启。

运行器保存轨迹和数值记录，不自动生成对比视频。检查 `provenance.json` 中的实际参数与加载库；运行完成不等于物理验收通过。
