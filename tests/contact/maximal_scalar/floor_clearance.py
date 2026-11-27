"""Observe the Franka closing stroke with the original control and contact law."""
import numpy as np


def observe(sim, controller, model, out, hold=False):
    if hold:
        # Stop at the last committed state before the leading edge goes under.
        # Hold one second, then complete the same closure eight times slower.
        end = 243+8*(150-123)
        targets = controller.targets.numpy()
        frames = 123+np.maximum(0,np.arange(124,end+1)-243)/8
        for j in range(targets.shape[1]):
            targets[124:end+1,j] = np.interp(frames,np.arange(123,151),
                                               targets[123:151,j].copy())
        controller.targets.copy_(targets)
    else:
        end = 150
    run = sim.capture_run(controller=controller, record=end)
    run.launch(80)
    solver = sim.solvers[0]
    plane = solver.plane.data
    owner = np.asarray(model.data.vertex_body)
    ids = [np.flatnonzero(owner == i) for i in (8, 9)]
    original = solver.accept
    rows = []
    def record(reset):
        original(reset)
        anchor = solver.integration.anchor[0].numpy()
        active = plane.active[0].numpy()[:,0]
        force_z = plane.state[0].numpy()[:,2,0]
        rows.append([frame, len(rows)%6, *[x for finger in ids for x in
                    (anchor[finger,2].min(), active[finger].sum(), force_z[finger].sum())]])
    solver.accept = record
    try:
        for frame in range(81, (124 if hold else end+1)):
            run._frame()
            assert not run.result()['error']
            run.state[1:2].fill_(frame)
    finally:
        solver.accept = original
    if hold:
        run.launch(end-123)
        assert run.result()['completed']==end and not run.result()['error']
    assert len(rows)==(43 if hold else 70)*6
    rec = run.records[0]
    np.savez_compressed(out/'clearance.npz', q=rec.positions[:end+1].numpy(),
                        pose=rec.poses[:end+1].numpy(), commands=rec.controls[1:end+1].numpy(),
                        pad_cloth_load=rec.body_loads[:end+1].numpy()[:,[8,9]], plane=rows)
