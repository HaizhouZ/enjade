"""Matched transient mesh-friction interventions before the first fold."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from grasp_onset import CHECKS, REFERENCES, install
from run import HERE, ExperimentRecord, Scalar, SharedSimplex, fr


def case(mode, first, end, coefficient, library, backend, reference, out, record):
    model, _, _, sim, _, _, controller = fr.setup_joint_dat_workspace()
    world, solver = sim.worlds[0], sim.solvers[0]
    scalar = Scalar(solver.joint_acceptance, model, library, historical_endpoint=mode != 'anchor')
    scalar.solver = SharedSimplex(solver.joint_acceptance, backend)
    if mode == 'defer':
        install(solver, mode)
    if not (out/'model.npz').exists():
        model.save(out/'model.npz')
        record.case(mode, sim, out/'model.npz')
    run = sim.capture_run(controller=controller, record=420)
    def advance(n):
        run.launch(n)
        assert run.result()['error'] == 0
    advance(first-1)
    np.testing.assert_array_equal(world.positions(), reference[first-1])
    original = world.settings.numpy()
    assert np.isclose(original[2],1.6) and np.isclose(original[11],0.7)
    def set_mesh(value):
        world.settings[2:3].fill_(float(value))
        new = solver.integration.settings.numpy()[0]
        expected = original.copy()
        expected[2] = value
        np.testing.assert_array_equal(new,expected)
    set_mesh(coefficient)
    advance(end-first+1)
    set_mesh(original[2])
    advance(420-end)
    rec = run.records[0]
    q, pose = rec.positions.numpy(), rec.poses.numpy()
    if coefficient == original[2]:
        np.testing.assert_array_equal(q,reference)
    ids = np.asarray([1,2,3,42,43,44,83,84,85])
    hand = pose[180:,7]
    rel = np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
                          (q[180:,ids].mean(1)-hand[:,:3])[...,None])[...,0]
    return dict(first=first,end=end,mesh_friction=float(coefficient), plane_friction=float(original[11]),
                drift_mm=float(1000*np.linalg.norm(rel-rel[0],axis=1).max()),
                frames=list(range(100,181)), patch_top_mm=(1000*q[100:181,ids,2].max(axis=1)).tolist(),
                right_y_mm=(1000*(pose[100:181,9,1]-pose[89,9,1])).tolist())


def right_outer(mode, rounds, library, backend, reference, out, record):
    model, _, _, sim, _, _, controller = fr.setup_joint_dat_workspace()
    world, solver = sim.worlds[0], sim.solvers[0]
    scalar = Scalar(solver.joint_acceptance, model, library, historical_endpoint=mode != 'anchor')
    scalar.solver = SharedSimplex(solver.joint_acceptance, backend)
    if mode == 'defer':
        install(solver, mode)
    if not (out/'model.npz').exists():
        model.save(out/'model.npz')
        record.case(mode, sim, out/'model.npz')
    run = sim.capture_run(controller=controller, record=420)
    run.launch(113)
    assert run.result()['error'] == 0
    np.testing.assert_array_equal(world.positions(), reference[113])
    refresh = solver.refresh_outer
    accept = solver.accept
    owner = np.asarray(model.data.vertex_body)
    history = world.contact_history
    observations = []

    def change(first):
        refresh(first)
        count = int(solver.integration.status.numpy()[0, 1])
        slots = history.rows[:count].numpy().astype(int)
        slots = slots[slots >= 0]
        ids = history.ids.numpy()[:, slots]
        contributes = (ids >= 0) & (history.weights.numpy()[:, slots] != 0)
        select = ((owner[ids] == 9) & contributes).any(0) & ((owner[ids] < 0) & contributes).any(0)
        observations.append(dict(rows=len(slots), right_rows=int(select.sum())))
        if len(observations) in rounds and select.any():
            mu = history.data[12].numpy().copy()
            np.testing.assert_allclose(mu[slots[select]], 1.6)
            mu[slots[select]] = 0
            history.data[12].copy_(mu)

    def observe(reset):
        trial = float(solver.integration.trial.numpy()[0,1,2])
        accept(reset)
        if not reset:
            observations[-1].update(trial_z_mm=1000*trial,
                                    accepted_z_mm=1000*float(solver.integration.anchor.numpy()[0,1,2]))

    solver.refresh_outer,solver.accept = change,observe
    run._frame()
    assert len(observations) == 5 and solver.integration.status.numpy()[0,2] == 0
    # _frame latches status and records physical frame 114. The captured loop's
    # finish stage would advance the frame counter before executing the next one.
    run.state[1:2].fill_(114)
    run.launch(306)
    assert run.result()['completed'] == 420 and run.result()['error'] == 0
    q = run.records[0].positions.numpy()
    if not rounds:
        np.testing.assert_array_equal(q,reference)
    ids = [1,2,3,42,43,44,83,84,85]
    hand = run.records[0].poses.numpy()[180:,7]
    rel = np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
                          (q[180:,ids].mean(1)-hand[:,:3])[...,None])[...,0]
    return dict(rounds=rounds,observations=observations,
                top120_mm=float(q[120,ids,2].max()*1000),
                drift_mm=float(1000*np.linalg.norm(rel-rel[0],axis=1).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=REFERENCES,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--right-outer',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source=CHECKS/REFERENCES[args.mode]/'trajectory.npz'
    library=CHECKS/('maximal-scalar-native' if args.mode=='anchor' else 'maximal-scalar-endpoint-native')/'libmaximal_scalar_dat.so'
    backend=CHECKS/'franka-adaptive951/adaptive.so'
    with ExperimentRecord(args.output,[__file__, HERE/'grasp_onset.py', HERE/'initial_accept.py', HERE/'run.py', library,backend,source]) as record, np.load(source) as z:
        reference=z['q'][:421]
        results=[]
        if args.right_outer:
            for rounds in ([], [1,2,3,4,5], [4], [1,2,3], [5]):
                results.append(right_outer(args.mode,rounds,library,backend,reference,args.output,record))
                (args.output/'outer.json').write_text(json.dumps(results,indent=2))
                gc.collect()
            return
        for first,end,mu in [(100,120,np.float32(1.6)), (100,120,0.), (114,120,0.), (114,114,0.)]:
            results.append(case(args.mode,first,end,mu,library,backend,reference,args.output,record))
            (args.output/'windows.json').write_text(json.dumps(results))
            gc.collect()


if __name__=='__main__':
    main()
