# BSR + burst 恢复

2026-10-11。用户明确指定 BSR + burst 是已验收的最佳性能路径，要求找回误删实现；历史记录中的未验收标记不再代表当前授权。

- [x] 从清理前归档找回 BSR 原始源码及契约。
- [x] 找到本任务本地执行日志中的原始 burst CUDA 源码、生成器及后续修改。
- [x] 按原修改顺序恢复对称 BSR、burst、状态回写融合、直接装配和完整帧接入。
- [x] 编译并运行恢复路径；明确区分历史测量和恢复后测量。
- [x] 将可复现源码纳入版本控制，防止再次被 results 清理删除。

来源：`/home/harper/Documents/vertex_lab-handoff-20261011.tar.gz` 和该任务本地执行日志。恢复在 `/tmp/burst-recovery/tree` 隔离目录中进行，未回滚当前生产源码。历史测量文件不从重放脚本生成的占位结果恢复。

## 恢复后验证

- 原版核心装配/求解代码按历史修改还原，仅调整 include 路径。逐文件来源与 SHA256：`src/vertex_lab/burst/recovery-sources.json`。
- 恢复对称 BSR、288-thread burst（72 registers、zero spills）、indexed128 直接输出装配、62 次刚体状态/点坐标调用融合及 burst epilogue 回写。
- 2026-10-11：Franka45×45、dt=1/120、20×5、RF，frame144 **完整帧回放**，包含原生搜索、DAT、AL。1/8/16 worlds 全部通过：indexed128 与 BSR 对照最终状态逐位一致；重放确定；未覆盖接触数为0。不是从第0帧全程采用 burst 的抓取测试。
- 原生执行带与 Simulation 本帧结果逐位一致；BSR checkpoint RHS 与 CSR 相同，矩阵相对差 `2.6653e-10`、位移相对差 `2.5446e-7`。相对原生最终位置差仍按用户已接受的 BSR 结果报告，不以此拒绝恢复。
- 运行进程禁止导入 TileLang/TVM，禁止启动编译子进程，检查通过。原版预编译产物重新生成成功。

本次 CUDA event 完整帧中位耗时（5次还原状态回放；非 Nsight 数据，不冒充历史基准）：

| worlds | native ms | BSR+burst ms | indexed128+BSR+burst ms |
|---:|---:|---:|---:|
| 1 | 10.132 | 6.424 | 6.908 |
| 8 | 15.524 | 14.931 | 14.280 |
| 16 | 30.905 | 29.453 | 28.094 |

## 可复现入口

```bash
PYTHONPATH=src NVCC=/home/harper/miniconda3/bin/nvcc .venv/bin/python -m vertex_lab.burst.build --with-reference
PYTHONPATH=src .venv/bin/python tests/performance/check_burst.py --worlds 1,8,16
```

第一次运行生成本机 capture；后续 `--reuse-snapshot` 复用它。源码位于 src/tests，运行数据才放 results，离线产物放 `src/vertex_lab/burst/artifacts`。正式内核和用于历史对照的4个内核分开，后者仅 `--with-reference` 构建。

恢复范围是原 BSR+burst 实现及原完整帧接入，**普通 Simulation 构造的默认选择未切换**；本次没有把依赖帧接触拓扑规划的历史接入冒充通用逐帧安装器。用户接受数值结果这一点已落实，不以旧的拒绝记录作为默认通路迁移的阻碍。

全部找回的241份历史源码/生成器另有安全归档：`/home/harper/Documents/vertex_lab-burst-recovered-20261011.tar.gz`。归档不把缺失的历史测量文件伪装为已恢复；当前结果位于 `results/burst-recovery/recovery.json`。
