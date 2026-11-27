# 接触实验交接 · 2026-11-27

## Franka 中央抓持通过十秒保持

314/kp4，布中央预置 22 mm 褶，指夹张开且接触力历史为空。从第零帧抬升到第 257 帧，随后保持 1200 帧，120 Hz。使用超弹性、原生最大坐标 ABD PCG、5 outer × 10 PCG。Hybrid 毫米方案在预测和前四次修正使用最大坐标标量 DAT 加点 DAT，最后一次修正使用毫米目标的空间 dual simplex。FB 零点取布 0.5 mm、刚体 0 mm。

漂移取相同九个布材料点中心在手掌局部坐标中的十秒净位移。两组均完成保持，两指持续承载。四次运行至第 257 帧的位置和刚体位姿逐帧一致。低频修正从第 258 帧开始。

| 保持设置 | 十秒漂移 | 保持段平均整帧耗时 |
|---|---:|---:|
| 关闭低频修正 | 10.75–11.16 mm | 5.65–5.70 ms |
| 64 模态，交换顺序复测 | 2.03 mm，两次一致至 0.01 mm | 5.79–5.82 ms |

低频修正使这组漂移减少约 81%。此前最大坐标、无低频对照为 8.18 和 8.63 mm。按本轮“无大幅退步”的标准，中央保持通过。历史亚毫米记录使用不同配置。[逐次测量](franka-center-hold-2026-11-27.json)

复现实验使用已有 AOT 和 314/kp4 本地输入。两次运行各指定新目录。

```sh
runs=$(mktemp -d)
off_dir="$runs/baseline"
on_dir="$runs/coarse64"
.venv/bin/python tests/contact/check_center_hold_controller.py hessian replay "$off_dir" --hybrid-mm-hold
.venv/bin/python tests/contact/check_center_hold_controller.py hessian replay "$on_dir" --hybrid-mm-hold --hold-coarse64
```

## 首抓记录的适用范围

平布边缘抓取另用倾斜控制器。已有同状态实验表明，保留第 89 帧的 α 解并交换后续关节指令，就能避免该次右指越边。该失败按抓取控制问题记录。单次越边不足以判定 α 与毫米目标的普遍滑移差异。中央预褶抓持的通过结论只覆盖上述抬升及保持工况。

其他场景的配置、失败输入、回放测量与旧方案见[历史实验日志](archive/contact-experiment-log-through-2026-11-27.md)。[接触测试入口](../../tests/contact/README.md)
