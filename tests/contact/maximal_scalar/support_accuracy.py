"""Matched-state solver-budget comparison on the compliant Franka grasp."""
from contextlib import contextmanager

import numpy as np

from vertex_lab.common import runtime as gpu


def save(ctrl, run, status, out):
    if status['error'] or status['completed'] != run.capacity:
        raise RuntimeError(status)
    record = run.records[0]
    np.savez_compressed(out/'support-input.npz', target=ctrl.targets.numpy(),
                        q=record.positions.numpy(), pose=record.poses.numpy(),
                        drive=record.controls.numpy())


@contextmanager
def budget(sim, outer, inner):
    pcg = sim.solvers[0].pcg
    original = sim.sweeps, pcg.inner
    try:
        sim.sweeps, pcg.inner = outer, inner
        pcg._submit_solve = None
        yield
    finally:
        sim.sweeps, pcg.inner = original
        pcg._submit_solve = None


def readings(grasp, state):
    total, table = grasp.supports()
    z = [1000*float(state[ids,2].min()) for ids in grasp.pads]
    return [table[0], total[1], *z, total[0], table[1]]


FIELDS = 'left_table_N,right_N,left_min_mm,right_min_mm,left_total_N,right_table_N'


def replay(sim, ctrl, run, grasp, source, window, out, feedback_reference=None):
    first, last, outer, inner = window
    with np.load(source) as a:
        targets, q, pose, drive = (a[k] for k in ('target','q','pose','drive'))
    if not (1 < first <= last < len(q) and last <= run.capacity and min(inner, outer) >= 1):
        raise ValueError(window)
    r = run.records[0]
    solver = sim.solvers[0]
    joint = sim.worlds[0].joint_control
    ctrl.targets.copy_(targets)
    rows = []

    def check_prefix():
        np.testing.assert_array_equal(r.positions[:first].numpy(), q[:first])
        np.testing.assert_array_equal(r.poses[:first].numpy(), pose[:first])
        np.testing.assert_array_equal(r.controls[1:first].numpy(), drive[1:first])

    if feedback_reference is None:
        run.launch(first-1)
        if run.result()['error']:
            raise RuntimeError(run.result())
        check_prefix()
    if first == last and feedback_reference is None:
        # Eager outer loop exposes each iterate before the time step commits.
        joint.copy_(drive[first])
        accept, controller = solver.accept, run.controller
        def observe(reset):
            accept(reset)
            if not reset:
                state = solver.integration.anchor[0].numpy()
                rows.append([len(rows)+1, *readings(grasp,state)])
                if inner == 10 and len(rows) == 5:
                    np.testing.assert_array_equal(state, q[first])
        try:
            run.controller, solver.accept = (), observe
            with budget(sim,outer,inner):
                run._frame()
        finally:
            run.controller, solver.accept = controller, accept
        if run.result()['error'] or len(rows) != outer:
            raise RuntimeError(run.result())
        np.testing.assert_array_equal(r.controls[first].numpy(), drive[first])
        np.savetxt(out/'outer.csv', rows, delimiter=',', comments='', header='outer,'+FIELDS)
        return

    graph = gpu.Graph()
    controller = run.controller
    try:
        if feedback_reference is None:
            run.controller = ()
        with budget(sim,outer,inner), graph.capture():
            run._frame()
    finally:
        run.controller = controller

    def step(frame):
        graph.replay()
        if run.result()['error']:
            raise RuntimeError(run.result())
        run.state[1:2].fill_(frame)
        state = r.positions[frame].numpy()
        if (outer,inner) == (5,10):
            np.testing.assert_array_equal(state, q[frame])
            np.testing.assert_array_equal(r.poses[frame].numpy(), pose[frame])
        rows.append([frame, *readings(grasp,state)])

    if feedback_reference is not None:
        # Regenerate the exact feedback state up to the branch. segment writes
        # each subsequent position target from its own newly measured loads.
        launch = run.launch
        def branch(steps):
            frame = run.result()['completed'] + 1
            if frame < first:
                return launch(steps)
            assert steps == 1 and frame <= last
            step(frame)
            return run
        try:
            run.launch = branch
            grasp.segment(run,feedback_reference,1,last)
        finally:
            run.launch = launch
        check_prefix()
    else:
        for frame in range(first,last+1):
            # Freeze all nine drive rows, including gains and gravity feedforward.
            joint.copy_(drive[frame])
            step(frame)
            np.testing.assert_array_equal(r.controls[frame].numpy(), drive[frame])
    np.savetxt(out/'budget.csv', rows, delimiter=',', comments='', header='frame,'+FIELDS)
