"""Read the contact forces and DAT endpoints during first-fold edge capture."""
import argparse
from pathlib import Path

import numpy as np

from initial_accept import install
from run import ROOT, HERE, ExperimentRecord, Scalar, SharedSimplex, fr

CHECKS = ROOT / 'build/checks'
REFERENCES = {
    'anchor': 'scalar-dat-endpoint/anchor-control',
    'endpoint': 'scalar-dat-endpoint/endpoint-a',
    'defer': 'scalar-dat-initial/fold-defer',
}


def contact_forces(world, owner, soft_count):
    contacts = world.contact_snapshot()
    ids, weights = contacts['ids'], contacts['weights']
    force = contacts['lam']
    normal = contacts['normals']
    normal_force = (force * normal).sum(axis=1)[:, None] * normal
    is_plane = contacts['keys'][:, 0] < 0
    effective = (ids >= 0) & (weights != 0)
    result = np.zeros((3, soft_count, 2, 3))
    for channel, mask in enumerate([((owner[ids] == body) & effective).any(axis=1) for body in (8, 9)] + [is_plane]):
        for corner in range(4):
            vertex = ids[:, corner]
            selected = mask & effective[:, corner] & (vertex < soft_count)
            weighted = weights[selected, corner, None]
            for part, values in enumerate((normal_force, force - normal_force)):
                np.add.at(result[channel, :, part], vertex[selected], weighted * values[selected])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=REFERENCES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    library = 'maximal-scalar-native' if args.mode == 'anchor' else 'maximal-scalar-endpoint-native'
    scalar_lib = CHECKS / library / 'libmaximal_scalar_dat.so'
    backend = CHECKS / 'franka-adaptive951/adaptive.so'
    source = CHECKS / REFERENCES[args.mode] / 'trajectory.npz'
    inputs = [__file__, HERE/'initial_accept.py', HERE/'run.py', scalar_lib, backend, source]
    with ExperimentRecord(out, inputs) as record, np.load(source) as trajectory:
        model, _, _, sim, _, _, controller = fr.setup_joint_dat_workspace()
        solver, world = sim.solvers[0], sim.worlds[0]
        joint = solver.joint_acceptance
        scalar = Scalar(joint, model, scalar_lib, historical_endpoint=args.mode != 'anchor')
        scalar.solver = SharedSimplex(joint, backend)
        if args.mode == 'defer':
            install(solver, 'defer')
        model.save(out/'model.npz')
        record.case(args.mode, sim, out/'model.npz')
        run = sim.capture_run(controller=controller)
        q, pose = trajectory['q'], trajectory['pose']
        first, last = 100, 132
        run.launch(first-1)
        assert run.result()['error'] == 0
        owner = np.asarray(model.data.vertex_body)
        original = solver.accept
        ns = model.soft_vertex_count
        samples = []

        def observed(reset):
            anchor = solver.integration.anchor.numpy()[0, :ns].copy()
            trial = solver.integration.trial.numpy()[0, :ns].copy()
            body = joint.rigid.anchor.numpy()[0].copy()
            body_trial = joint.rigid.trial.numpy()[0].copy()
            forces = None if reset else contact_forces(world, owner, ns)
            original(reset)
            samples.append((anchor, trial, solver.integration.anchor.numpy()[0, :ns].copy(),
                            body, body_trial, joint.rigid.anchor.numpy()[0].copy(), forces))

        solver.accept = observed
        for frame in range(first,last+1):
            run.state[1:2].fill_(frame-1)
            np.testing.assert_array_equal(world.positions(), q[frame-1])
            run._frame()
            np.testing.assert_array_equal(world.positions(), q[frame])
            np.testing.assert_array_equal(world.body_pose.numpy(), pose[frame])
            assert len(samples) == 6 and int(solver.integration.status.numpy()[0, 2]) == 0
            fields = dict(zip(('anchor','trial','accepted','body','body_trial','body_accepted'), map(np.stack, zip(*(s[:6] for s in samples)))))
            np.savez_compressed(out/f'{frame}.npz', **fields, forces=np.stack([s[6] for s in samples[1:]]))
            samples.clear()


if __name__ == '__main__':
    main()
