# FBA / Vertex 测试运行方法

在仓库根目录执行，使用 `.venv/bin/python`。下面的输出目录必须不存在；重跑时换新目录。
只使用 `tests/contact/README.md` 列出的入口，不运行 results 内的历史脚本。
Vertex 只加载 `build/native/artifacts` 和 `build/native/pcg_artifacts`。
保持 target 初值、完整 VT/EE 和原定迭代预算；以每次保存的 provenance 为准。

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

原生平面夹层与禁用干预的对照：

```sh
.venv/bin/python tests/contact/run_al_initial_reproduction.py --controls-only --output results/contact-checks/vertex-new/control
```

复现 Vertex FB 实验（保留 Vertex 求解流程；不是直接运行上游 FBA）：

```sh
.venv/bin/python tests/contact/run_al_initial_reproduction.py --fb-reproduce --output results/contact-checks/vertex-new/fb-1
.venv/bin/python tests/contact/run_al_initial_reproduction.py --fb-reproduce --output results/contact-checks/vertex-new/fb-2
```

每次 FB 运行 200 帧、5×10。参考源码来自 `tests/contact/fixtures/al-fb-reference.zip`，有哈希检查。
`run_native.py --output DIR` 是另一套 curved-split 场景，不能冒充上述平面夹层的同输入对照。

当前接触改动的夹层／Franka 测试入口是 `run_franka_factor.py --case CASE --output DIR`：

- 先运行 `preflight`、`sandwich`；夹层通过后才运行 Franka，除非用户明确要求诊断。
- Franka 依次运行 `native`、`disabled`，再运行需要的 `zero` 或 `history`。
- 输出使用同一新目录下的同名子目录，例如 `vertex-transfer-new/native`；全部位于 `results/contact-checks/`。
- 候选运行会检查同级 preflight/native/disabled 记录、源码/AOT 哈希和禁用对照一致性。
- Franka 固定输入在 `build/production-acceptance/franka-combined`：1260 帧、5×10、ABD、关节 DAT8、线搜索开启。

检查输出中的 `provenance.json`、轨迹和数值记录；运行完成不等于物理验收通过。
