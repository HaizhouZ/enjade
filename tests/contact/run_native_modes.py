"""Native read-only full-system capture followed by offline FP64 mode analysis."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def dense_system(solver):
    import numpy as np
    d = solver.assembly.data
    rows, metadata = d.rows.numpy(), d.metadata.numpy()
    coefficients, inverse = d.coefficients.numpy(), d.inverse.numpy()
    matrix = np.zeros((solver.pcg.nodes * 3, solver.pcg.nodes * 3), np.float64)
    for i in range(solver.pcg.nodes):
        for column, reference in metadata[rows[4*i]:rows[4*i+1]]:
            offset = int(reference) >> 2
            block = (coefficients[offset:offset+6][np.array([[0,1,2],[1,3,4],[2,4,5]])]
                     if reference & 2 else coefficients[offset:offset+9].reshape(3, 3))
            matrix[3*i:3*i+3, 3*column:3*column+3] += block.T if reference & 1 else block
    for i in range(d.soft):
        matrix[3*i:3*i+3, 3*i:3*i+3] += inverse[3*i:3*i+3, 3:6]
    free = np.zeros(len(matrix), bool)
    for i in range(d.soft):
        free[3*i:3*i+3] = np.diag(inverse[3*i:3*i+3, :3]) > 0
    for i in range(d.bodies):
        start = 3*d.soft+6*i
        free[start:start+6] = np.diag(inverse[start:start+6, :6]) > 0
    return matrix, free


def analyze(path, vertex_body, soft, *, motion=None, output=None):
    import numpy as np
    from scipy.linalg import cholesky, solve_triangular, eigh, solve
    z = np.load(path)
    free = z['free']
    a = z['matrix'][np.ix_(free, free)]
    rhs, dx = z['rhs'][free].astype(float), z['direction'][free].astype(float)
    rows, q, centers = z['inputs'], z['trial'].astype(float), z['centers'].astype(float)
    ids = rows[:, :4].copy().view(np.int32)
    weights = rows[:, 4:8].astype(float)
    j = np.zeros((len(rows), 3, len(free)))
    for e in range(len(rows)):
        for vertex, w in zip(ids[e], weights[e]):
            if vertex < 0 or w == 0:
                continue
            if vertex < soft:
                j[e, :, 3*vertex:3*vertex+3] += w*np.eye(3)
            else:
                body = vertex_body[vertex]
                x, y, zz = q[vertex]-centers[body]
                c = 3*soft+6*body
                j[e, :, c:c+3] += w*np.eye(3)
                j[e, :, c+3:c+6] -= w*np.array([[0,-zz,y],[zz,0,-x],[-y,x,0]])
    j = j[:, :, free]
    h = rows[:, 11:17][:, np.array([[0,1,2],[1,3,4],[2,4,5]])].astype(float)
    gram = np.einsum('eai,eab,ebj->ij', j, h, j, optimize=True)
    contact_rhs = np.einsum('eai,ea->i', j, rows[:, 8:11].astype(float))
    asymmetry = float(abs(a-a.T).max())
    if asymmetry > 1e-5:
        raise RuntimeError(f'Asymmetric native matrix: {path}: {asymmetry}')
    bulk = (a+a.T)*.5-gram
    # No fallback, diagonal shift, or eigenvalue clipping.
    factor = cholesky(bulk, lower=True)
    left = solve_triangular(factor, gram, lower=True)
    c = solve_triangular(factor, left.T, lower=True).T
    mu, u = eigh((c+c.T)*.5)
    basis = solve_triangular(factor.T, u, lower=False)
    projected = u.T @ solve_triangular(factor, rhs, lower=True)
    projected_contact = u.T @ solve_triangular(factor, contact_rhs, lower=True)
    modal = projected/(1+mu)
    modal_contact = projected_contact/(1+mu)
    direct = solve(a, rhs, assume_a='pos')
    reconstructed = basis @ modal
    error = float(abs(reconstructed-direct).max())
    if error > 1e-7:
        raise RuntimeError(f'Mode reconstruction failed: {error}')
    free_ids = np.flatnonzero(free)
    zindices = np.flatnonzero((free_ids < 3*soft) & (free_ids % 3 == 2))
    target = zindices[np.argmax(dx[zindices])]
    motion_report = {}
    if motion is not None:
        before, after = motion
        if not np.array_equal(before['trial'], z['trial']):
            raise RuntimeError('Motion snapshot is not from the same frozen state')
        # Atomic slot allocation can differ across identical trajectories.
        # Canonical keys, not slot/append order, identify current rows.
        lookup = {tuple(key):i for i,key in enumerate(before['keys'])}
        if len(lookup) != len(z['keys']) or set(lookup) != set(map(tuple,z['keys'])):
            raise RuntimeError('Motion snapshot contact identities differ')
        order = np.array([lookup[tuple(key)] for key in z['keys']])
        before = {key:(before[key][order] if key in ('slots','inputs','state','keys','data','seen')
                       else before[key]) for key in before.files}
        if before['inputs'].tobytes() != z['inputs'].tobytes() or before['state'].tobytes() != z['state'].tobytes():
            raise RuntimeError('Matching identities have different frozen response/history')
        motion = (before,after)
        delta = (after['anchor'][:soft].astype(float)-before['anchor'][:soft])[:, 2]
        selected = int(np.argmax(delta-delta.mean()))
        target = int(np.flatnonzero(free_ids == 3*selected+2)[0])
        motion_report = dict(
            accepted_dz_m=float(delta[selected]),
            accepted_relative_dz_m=float(delta[selected]-delta.mean()),
            trial_anchor_before_m=float(before['trial'][selected,2]-before['anchor'][selected,2]),
            trial_anchor_after_m=float(after['trial'][selected,2]-after['anchor'][selected,2]),
            measured_trial_increment_m=float(after['trial'][selected,2]-before['trial'][selected,2]),
        )
    vertex = int(free_ids[target]//3)
    # Relative height rejects common rigid translation of the cloth. The
    # selected vertex is based on actual accepted motion, not free-fall repair.
    observation = basis[target].copy()
    if motion is not None:
        observation -= basis[zindices].mean(axis=0)
    contribution = observation*modal
    contact_contribution = observation*modal_contact
    history_contribution = np.zeros_like(contribution)
    if motion is not None:
        state, data = motion[0]['state'].astype(float), motion[0]['data'].astype(float)
        n, lam, k, episode = state[:,4:7], state[:,:3], state[:,3], state[:,7]
        relative = np.einsum('ei,eij->ej', weights, q[np.maximum(ids,0)]*(ids>=0)[:,:,None])
        slip = relative-data[:,:3]
        ln = np.einsum('ei,ei->e', n, lam)
        tangent_history = lam-n*ln[:,None]
        tangential_trial = tangent_history-k[:,None]*(slip-n*np.einsum('ei,ei->e',n,slip)[:,None])
        fn = np.einsum('ei,ei->e',n,rows[:,8:11].astype(float))/episode
        scale = np.minimum(1, data[:,12]*np.maximum(0,fn)/np.maximum(np.linalg.norm(tangential_trial,axis=1),1e-30))
        active = np.any(rows[:,8:11] != 0,axis=1)
        force_history = episode[:,None]*(n*ln[:,None]+scale[:,None]*tangent_history)
        force_history[~active] = 0
        history_rhs = np.einsum('eai,ea->i',j,force_history)
        history_modes = u.T@solve_triangular(factor,history_rhs,lower=True)/(1+mu)
        history_contribution = observation*history_modes
    order = np.argsort(abs(contact_contribution))[::-1]
    top = [dict(mode=int(i), mu=float(mu[i]), total_dz_m=float(contribution[i]),
                mesh_dz_m=float(contact_contribution[i]),
                history_dz_m=float(history_contribution[i]),
                other_dz_m=float(contribution[i]-contact_contribution[i])) for i in order[:12]]
    strongest = np.argsort(mu)[::-1][:12]
    result = dict(
        snapshot=path.stem, rows=len(rows), free_dofs=int(free.sum()), vertex=vertex,
        actual_pcg_dz_m=float(dx[target]), direct_dz_m=float(direct[target]),
        mesh_rhs_direct_dz_m=float(contact_contribution.sum()),
        mesh_history_direct_dz_m=float(history_contribution.sum()),
        mesh_remaining_direct_dz_m=float((contact_contribution-history_contribution).sum()),
        other_rhs_direct_dz_m=float((contribution-contact_contribution).sum()),
        observation='relative vertex-minus-cloth-mean z' if motion is not None else 'absolute vertex z',
        direct_observed_increment_m=float(contribution.sum()),
        pcg_observed_increment_m=float(dx[target]-dx[zindices].mean()) if motion is not None else float(dx[target]),
        **motion_report,
        mu_min=float(mu[0]), mu_max=float(mu[-1]),
        bulk_min_eigenvalue=float(eigh(bulk, subset_by_index=[0,0], eigvals_only=True)[0]),
        native_matrix_asymmetry_max=float(asymmetry),
        native_residual_reconstruction_max_N=float(abs(rhs-a@dx-z['residual'][free]).max()),
        native_linear_residual_max_N=float(abs(rhs-a@dx).max()),
        direct_linear_residual_max_N=float(abs(rhs-a@direct).max()),
        mode_reconstruction_max_m=error,
        top_mesh_displacement_modes=top,
        strongest_12_modes_mesh_dz_m=float(contact_contribution[strongest].sum()),
        largest_mesh_displacement_mode_eigenvalue_rank=int(
            len(mu)-np.searchsorted(mu, mu[order[0]])),
    )
    np.savez_compressed((output or path.parent)/(path.stem+'-modes.npz'), mu=mu,
                        dz=contribution, mesh_dz=contact_contribution,
                        history_dz=history_contribution,
                        direct=direct, pcg=dx, mesh_rhs=contact_rhs)
    return result


def offline(capture, motion, output):
    import hashlib
    import numpy as np
    if output.exists() or not output.is_relative_to(ROOT/'results/contact-checks'):
        raise ValueError('Require a fresh analysis directory')
    records = [json.loads((folder/'provenance.json').read_text()) for folder in (capture,motion)]
    for record in records:
        if record['status'] != 'complete' or record['changed_files']:
            raise RuntimeError('Incomplete input run')
    if not np.array_equal(np.load(capture/'trajectory.npz')['q'],np.load(motion/'neutral.npz')['q']):
        raise RuntimeError('Motion and operator trajectories differ')
    fixture = Path(__file__).with_name('fixtures')/'curved-split.npz'
    model = np.load(fixture)
    soft = int(np.count_nonzero(model['vertex_body'] < 0))
    output.mkdir()
    inputs = {}
    reports = []
    for path in sorted(capture.glob('f*-o?.npz')):
        pair = [motion/'neutral'/f'{path.stem}-{phase}.npz' for phase in ('before','after')]
        for filename, record, parent in [(path,records[0],capture),*[(f,records[1],motion) for f in pair]]:
            checksum=hashlib.sha256(filename.read_bytes()).hexdigest()
            if record['outputs'][str(filename.relative_to(parent))] != checksum:
                raise RuntimeError('Input hash differs')
            inputs[str(filename)] = checksum
        reports.append(analyze(path,model['vertex_body'],soft,
                               motion=tuple(np.load(f) for f in pair),output=output))
    for filename in [Path(__file__).resolve(),fixture.resolve()]:
        inputs[str(filename)]=hashlib.sha256(filename.read_bytes()).hexdigest()
    (output/'analysis.json').write_text(json.dumps(dict(
        runtime_changed=False, offline_precision='FP64', inputs=inputs,
        scope='Frozen current active set; history decomposition is not a new nonlinear trajectory',
        snapshots=reports),indent=2))
    print(output/'analysis.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--capture', type=Path, help='Analyze an existing complete capture offline')
    parser.add_argument('--motion', type=Path, help='Matching native-neutral before/after snapshots')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'results/contact-checks'):
        parser.error('Require a new output directory under results/contact-checks')
    os.environ['VERTEX_NATIVE_DIR'] = str(ROOT/'build/native')
    os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT/'build/native/artifacts')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    if args.capture:
        if not args.motion or args.native:
            parser.error('Offline analysis requires --motion and no --native')
        offline(args.capture.resolve(),args.motion.resolve(),output)
        return
    if not args.native:
        parser.error('Native capture requires --native')
    sys.path.insert(0, str(ROOT/'src'))
    import numpy as np
    from evidence import ExperimentRecord, digest
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.runtime import Simulation, SolverSettings
    fixture = Path(__file__).with_name('fixtures')/'curved-split.npz'
    if digest(fixture) != json.loads(fixture.with_suffix('.json').read_text())['sha256']:
        raise RuntimeError('Fixture changed')
    native = args.native.resolve()
    old = json.loads((native/'provenance.json').read_text())
    if old['status'] != 'complete' or old['changed_files']:
        raise RuntimeError('Invalid baseline')
    expected = {k:v for k,v in old['cases'][0].items() if k != 'name'}
    baseline = np.load(native/'native-1.npz')['q']
    output.mkdir()
    with ExperimentRecord(output, [fixture, fixture.with_suffix('.json'),
                                  native/'native-1.npz', native/'provenance.json']) as record:
        for path, checksum in old['files'].items():
            if '/build/native/' in path and record.hashes.get(path) != checksum:
                raise RuntimeError('AOT mismatch')
        model = Model.load(fixture)
        sim = Simulation([model], dt=.01, sweeps=5, substeps=1,
                         gravity=(0,0,-9.81), cache_capacity=262144,
                         solver_options=SolverSettings(inner=10, residual_forwarding=True,
                             linesearch=False, dat_max_passes=2, affine_bodies=False,
                             joint_dat=False, coupled_contact=False))
        sim.graph = None
        record.case('native-capture', sim, fixture, expected=expected)
        solver = sim.solvers[0]
        original = solver.pcg.solve
        iteration = 0
        files = []

        def capture():
            nonlocal iteration
            iteration += 1
            frame, outer = (iteration-1)//5+1, (iteration-1)%5+1
            selected = frame in (10,50,100,150,180,200)
            if selected:
                matrix, free = dense_system(solver)
                h = solver.contact.history
                count = int(h.control.numpy()[0,1])
                slots = h.rows.numpy()[0,:count]
                packet = dict(matrix=matrix, free=free,
                              rhs=solver.assembly.data.rhs.numpy().copy(),
                              trial=solver.integration.trial.numpy()[0].copy(),
                              centers=solver.contact.trial_pose.numpy()[0,:,:3].copy(),
                              inputs=solver.contact.inputs.numpy()[0,slots].copy(),
                              keys=h.keys.numpy()[0][:,slots].T.copy(),
                              state=h.state.numpy()[0,slots].copy(),
                              slots=slots.copy())
            original()
            if selected:
                packet['direction'] = solver.assembly.data.displacement.numpy().ravel().copy()
                packet['residual'] = solver.assembly.data.residual.numpy().ravel().copy()
                path = output/f'f{frame:03}-o{outer}.npz'
                np.savez_compressed(path, **packet)
                files.append(path)
        solver.pcg.solve = capture
        positions = [sim.worlds[0].positions().copy()]
        try:
            for _ in range(200):
                sim.step()
                positions.append(sim.worlds[0].positions().copy())
        finally:
            np.savez_compressed(output/'trajectory.npz', q=np.asarray(positions))
        if not np.array_equal(np.asarray(positions), baseline):
            raise RuntimeError('Read-only capture changed native trajectory')
        print('Native capture: 200 frames bitwise equal', flush=True)
        model_arrays = np.load(fixture)
        reports = []
        for path in files:
            reports.append(analyze(path, model_arrays['vertex_body'], model.soft_vertex_count))
            (output/'analysis.json').write_text(json.dumps(dict(
                bitwise_equal_native=True, runtime_changed=False,
                offline_precision='FP64', snapshots=reports), indent=2))
        print(output/'analysis.json')


if __name__ == '__main__':
    main()
