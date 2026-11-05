# 接触实验、结果与 AOT 清理

用户要求：进一步清理代码、过时 results/AOT，特别限制可调用的测试脚本。
此清理不改变生产数值算法，不声称解决夹层振动。

## 当前可调用入口

`tests/contact/run_native.py` 是当前接触调查唯一启用入口。固定原生模型和配置，没有实验选择、任意模型路径或迭代预算参数。输出只能是 `results/contact-checks/` 下的新目录。

旧 `tests/robot/check_franka_double_fold.py` 已明确拒绝执行：旧代码固定覆盖同一输出目录。原始代码已归档。Franka 验收仍应在夹层通过后进行。

其他单元测试源代码保留，不代表均已验证可用，也不应自动全套执行。新实验需先明确唯一变化项并验证中性对照，再加入 `tests/contact/README.md`。

## 清理内容

- 删除 126 份历史 AOT 清单和对应/残留构建文件；现用两份清单及其引用的 715 个文件保留并校验。
- 清除 build 中其他无清单的旧编译产物，保留现用构建与依赖包。
- 4,985 个过时 results 文件先归档校验，再从执行树移除；所有 results 下的 Python 脚本移出，避免误跑。
- 历史 build 输出和源码副本归档移出；保留现用 native、production-acceptance 场景输入、dobb-bvh/warm 固定输入及交接记录。
- 保留原生基线、stiffness-history 诊断数据和新基线验证结果。历史证明链中的源码/输出可能已经归档，不应把旧路径缺失解释为本次实验失败。

仓库外归档：`/home/harper/Documents/vertex_lab_archive/20261103-contact-cleanup/`。

| 文件 | 内容 |
| --- | --- |
| `historical-results.zip` | 历史结果、实验源码，以及退役 Franka 入口原文 |
| `historical-build.zip` | 旧 build 输出与源码副本；已删除的旧 AOT 二进制不保留 |
| `retired-aot-manifests.zip` | 退役 AOT 清单，仅供识别旧结果 |
| `aot-removal.json` / `loose-old-binaries.json` | 删除清单及现用 AOT 文件哈希 |
| `results-removal.json` / `build-removal.json` | 结果与 build 移除清单、归档 SHA256 |
| `retired-result-links.json` | 退役旧结果软链接的目标记录 |

归档只用于查证，不应解压回执行树当作现行入口。AOT 必须从现行源码构建，不能恢复旧清单作为回退。

## 验证

- 新入口完成两次 200 帧（201 保存状态），两次逐位一致。
- 与保留的原生 `code-audit-native-final/native-1.npz` 逐位一致，最大坐标差 0。
- 拒绝 `--experiment` 等旧选项；拒绝已有输出目录；拒绝输出到规定目录以外。
- 退役 Franka 入口在加载仿真之前报错。
- 原始数值实现和现用 AOT 内容未修改。该检查只证明本次入口迁移/清理未改变此基线，不证明振动验收通过。

验证结果：`results/contact-checks/cleanup-native-20261103/`。

## 最终状态

- build：约 23 GB → 321 MB；results：约 3.7 GB → 183 MB；现用 native：约 1.6 GB → 118 MB。这些是仓库占用，历史数据移到仓库外归档，不等于全部释放磁盘空间。
- 87,094 个历史 build 条目归档校验后移出。15 个旧 root 所有的文件无法直接 unlink，所在剩余目录已移到归档目录 permission-remainders，不再位于仓库或可选构建路径。
- 清理脚本自身也已归档移出，避免误执行重复清理。
- 最终验证：715 个现用 AOT 文件哈希不变；results 中 Python 文件为零；新入口拒绝非法选项、重复输出和越界输出；旧 Franka 入口明确拒绝。
- 机器记录：build/contact-handoff-20261103/final-verification.json。生产 src 未修改，没有提交或回滚历史改动。
