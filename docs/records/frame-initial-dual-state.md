# 帧初双状态初始化修正（2026-11-01）

用户要求按照原双状态设计修正帧初：动态 soft/6D/ABD 的 trial、anchor 从上一帧提交状态开始，惯性 target 单独保存；保留固定/运动学目标，不在 DAT 后覆写 trial；取消地面专用初始 trial 修正。

- [x] 更新 dual-state 和 plane-contact 合同。
- [x] 修改 soft、6D、ABD 帧初初始化及保留控制目标。
- [x] 定向核验状态和惯性 target，以及刚体、地面、夹层、抓取场景。
- [x] 记录失败和限制，不以状态单测替代场景正确性。

数学参考：`docs/math/runtime.md`、`docs/math/affine-body-dynamics.md`；本次不修改数学定义。

隔离 AOT `/tmp/frame-init-native` 使用原有 manifest，局部构建 `solver.vertex_kernels.predict_planes_program`、`solver.vertex_kernels.vertex_complete_program`、`model.body.body_state_program`、`model.affine.state_program`。真实生产 AOT 尚未更新，必须和并行 contact 修改统一增量构建，不能用隔离 manifest 覆盖生产。

`VERTEX_NATIVE_DIR=/tmp/frame-init-native .venv/bin/python tests/motosim/check_frame_initial.py`：动态软体、6D、ABD 的 trial/anchor 初值及独立重力惯性目标正确，固定软体和运动学体目标正确。`check_outer_transitions.py` 的 W1/W8 状态、诊断及 DAT 准备通过，`check_state_ownership.py` 通过。

原完整预算 `tests/motosim/run.py` 和 `audit.py`：cloth_ground_box、two_gripper_grasping、free_flyer_drop 通过当前验收；cloth_sandwich 完成100帧但无搜索时面积比 0.0644–4.1631，不通过。不得把运行完成写成该场景验收通过。

夹层同模型数值数组逐位相同、dt=10ms、20×10、RF、DAT 2轮：帧80–100逐点减布平均后的最大z峰峰，旧帧初/无线搜索 19.049mm，新帧初/无线搜索 7.856mm，旧帧初/线搜索 0.907mm，新帧初/线搜索 0.0449mm。新线搜索面积比 0.955–1.060。线搜索使用隔离库复制时的原版本，不含后续并行线搜索修复；轨迹独立演化，不构成逐帧因果证明。

尚未关闭：无线搜索夹层波动及面积异常；更改帧初后性能、完整多world及其它场景仍需单独验收。

## 共享最终库复验

接触代理完成修改并停止写产物后，执行一次合并增量构建：

```sh
PYTHONPATH=src .venv/bin/python -m vertex_lab.aot.build --output build/native/artifacts --only solver.vertex_kernels.predict_planes_program solver.vertex_kernels.vertex_complete_program model.body.body_state_program model.affine.state_program solver.soft_linesearch.terms_program contact.contact_area.finish_program contact.contact_area.persistent_geometry_program --jobs 4
```

构建 37 variants，退出码0，日志 `/tmp/frame-init-final-aot.log`。`.venv/bin/python tests/motosim/check_frame_initial.py` 四项通过。最终库原配置帧全程：布-地面盒和双夹爪现有 audit 通过；夹层20×10、RF、2 DAT 无线搜索运行完成但面积比0.0644–3.8118，现有面积 gate 失败；线搜索开启时面积比0.9553–1.0596通过。帧80–100的单顶点相对布平均最大z峰峰，分别为4.890mm和0.04493mm；双夹爪现行冲击窗口波动0.5161mm并通过现有阈值。源数据 `/tmp/frame-init-final-*`。两个不同生产代码组合的轨迹独立演化，不能把振幅差单归因于某一改动。

2026-11-01更正：上述最终库场景采用的 `response_publish_fused`、`response_birth` 及 `outer_finish` 有旧内联实现，和当时源码不一致；场景不能作为当前零力/episode逻辑或帧初影响的干净单因素证据。已单独重建发布核，fused重建和全场景复验进行中；详细见 release-retest 的 AOT 更正记录。状态探针与软件控制初始值的直接断言仍可参考，但不构成最终组合全场景验收。
