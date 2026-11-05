"""One mesh-force branch intervention, with mandatory native neutrality."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = {1, 10, 50, 100, 150, 180, 200}


def main(publication=None, intervention='continuous'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--native', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'results/contact-checks') or output.exists():
        parser.error('Output must be a fresh directory in results/contact-checks')
    native = args.native.resolve()
    provenance = json.loads((native / 'provenance.json').read_text())
    if provenance['status'] != 'complete' or provenance['changed_files']:
        parser.error('Native evidence is incomplete or changed')
    os.environ['VERTEX_NATIVE_DIR'] = str(ROOT / 'build/native')
    os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT / 'build/native/artifacts')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from evidence import ExperimentRecord, digest
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.runtime import Simulation, SolverSettings

    fixture = Path(__file__).with_name('fixtures') / 'curved-split.npz'
    metadata = json.loads(fixture.with_suffix('.json').read_text())
    if digest(fixture) != metadata['sha256']:
        raise RuntimeError('Fixture changed')
    baseline = np.load(native / 'native-1.npz')['q']
    if baseline.shape[0] != 201 or not np.array_equal(
        baseline, np.load(native / 'native-2.npz')['q']
    ):
        raise RuntimeError('Need two identical complete native runs')
    expected = {k: v for k, v in provenance['cases'][0].items() if k != 'name'}
    output.mkdir(parents=True, exist_ok=False)
    metrics = []
    with ExperimentRecord(output, [fixture, fixture.with_suffix('.json'),
                                  native / 'native-1.npz', native / 'provenance.json']) as record:
        record.data['intervention'] = intervention
        record.write()
        # Current AOT must be the same binaries used by the external baseline.
        for path, checksum in provenance['files'].items():
            if '/build/native/' in path and record.hashes.get(path) != checksum:
                raise RuntimeError(f'AOT differs from baseline: {path}')
        for name, enabled in [('neutral', False), (intervention, True)]:
            model = Model.load(fixture)
            if (model.contact.reference_area or model.contact.damping
                    or model.analytic_collision):
                raise RuntimeError('Adapter supports undamped native mesh only')
            sim = Simulation(
                [model], dt=.01, sweeps=5, substeps=1,
                gravity=(0, 0, -9.81), cache_capacity=262144,
                solver_options=SolverSettings(
                    inner=10, residual_forwarding=True, linesearch=False,
                    dat_max_passes=2, affine_bodies=False, joint_dat=False,
                    coupled_contact=False,
                ),
            )
            sim.graph = None
            record.case(name, sim, fixture, expected=expected)
            solver = sim.solvers[0]
            hook = (publication or ResponsePublication)(solver, enabled, output / name)
            split = len(solver.contact.refresh_calls[0])
            solver.refresh_calls = tuple(
                stages[:split] + (hook,) + stages[split:]
                for stages in solver.refresh_calls
            )
            original_finish = solver.finish_outer

            def finish():
                original_finish()
                hook.save('after')

            solver.finish_outer = finish
            trajectory = [sim.worlds[0].positions().copy()]
            try:
                for frame in range(1, 201):
                    sim.step()
                    q = sim.worlds[0].positions().copy()
                    if q.dtype != np.float32 or not np.isfinite(q).all():
                        raise RuntimeError('Invalid FP32 trajectory')
                    trajectory.append(q)
                    if frame % 50 == 0:
                        print(f'{name}: {frame}/200', flush=True)
            finally:
                np.savez_compressed(output / f'{name}.npz', q=np.asarray(trajectory))
                (output / f'{name}-outers.json').write_text(json.dumps(hook.metrics, indent=2))
            q = np.asarray(trajectory)
            if not enabled and not np.array_equal(q, baseline):
                raise RuntimeError('Neutral response publication differs from native')
            soft = model.soft_vertex_count
            z = q[:, :soft, 2].astype(np.float64)
            relative = z - z.mean(axis=1, keepdims=True)
            metric = dict(arm=name, frames=200, outers=hook.outer,
                          bitwise_equal_native=bool(np.array_equal(q, baseline)),
                          changed_rows=sum(m['changed_rows'] for m in hook.metrics),
                          late_relative_z_second_difference_rms_m=float(
                              np.sqrt(np.mean(np.diff(relative[100:], n=2, axis=0)**2))),
                          stability_accepted=False)
            metrics.append(metric)
            (output / 'summary.json').write_text(json.dumps(metrics, indent=2))
    print(output / 'summary.json')


class ResponsePublication:
    def __init__(self, solver, enabled, output):
        self.solver, self.enabled, self.output = solver, enabled, output
        self.outer, self.metrics = 0, []
        output.mkdir()

    def state(self):
        import numpy as np
        s = self.solver
        h = s.contact.history
        # DAT reuses integration.status[1] after finish_outer; history owns
        # the published extent across both response and endpoint captures.
        count = int(h.control.numpy()[0, 1])
        slots = h.rows.numpy()[0, :count].copy()
        if np.any(slots < 0):
            raise RuntimeError('Unpublished contact slot')
        return dict(
            slots=slots, inputs=s.contact.inputs.numpy()[0, slots].copy(),
            state=h.state.numpy()[0, slots].copy(),
            keys=h.keys.numpy()[0][:, slots].T.copy(),
            data=h.data.numpy()[0][:, slots].T.copy(),
            seen=h.seen.numpy()[0, slots].copy(),
            trial=s.integration.trial.numpy()[0].copy(),
            anchor=s.integration.anchor.numpy()[0].copy(),
        )

    def save(self, phase):
        import numpy as np
        frame, outer = (self.outer - 1) // 5 + 1, (self.outer - 1) % 5 + 1
        if frame in SAMPLES:
            np.savez_compressed(self.output / f'f{frame:03}-o{outer}-{phase}.npz',
                                **self.state())

    def __call__(self):
        import numpy as np
        self.outer += 1
        s, h = self.solver, self.solver.contact.history
        snapshot = self.state()
        slots, rows, state, data, q = (snapshot[k] for k in
                                      ('slots', 'inputs', 'state', 'data', 'trial'))
        if len(slots) != int(s.integration.status.numpy()[0, 1]):
            raise RuntimeError('Published history extent differs at response boundary')
        self.save('before')
        ids = rows[:, :4].copy().view(np.int32)
        weights, normal, lam = rows[:, 4:8], state[:, 4:7], state[:, :3]
        x = np.zeros((len(rows), 3), np.float32)
        for corner in range(4):
            valid = ids[:, corner] >= 0
            x[valid] += weights[valid, corner, None] * q[ids[valid, corner]]
        depth = data[:, 15] - np.sum(normal * x, axis=1, dtype=np.float32)
        active = np.any(rows[:, 8:11] != 0, axis=1)
        affected = (depth < 0) & (data[:, 14] > 0) & active
        before_force = rows[:, 8:11].copy()
        if self.enabled and affected.any():
            at = np.flatnonzero(affected)
            n, l, k = normal[at], lam[at], state[at, 3]
            old_normal = np.sum(n * l, axis=1, dtype=np.float32)
            fn = np.maximum(np.float32(0), old_normal + k * (depth[at] - data[at, 14]))
            slip = x[at] - data[at, :3]
            ns = np.sum(n * slip, axis=1, dtype=np.float32)
            tangent = l - n * old_normal[:, None] - k[:, None] * (slip - n * ns[:, None])
            length = np.sqrt(np.sum(tangent * tangent, axis=1, dtype=np.float32))
            limit = data[at, 12] * fn
            scale = np.minimum(np.float32(1), limit / np.maximum(length, np.float32(1e-30)))
            force = state[at, 7, None] * (n * fn[:, None] + tangent * scale[:, None])
            rows[at, 8:11] = force
            # Same native undamped curvature and force-gated activation.
            rows[at, 11:17] = 0
            alive = np.sum(force * n, axis=1, dtype=np.float32) > 0
            alpha = np.where(alive & (data[at, 12] > 0), state[at, 7] * k, np.float32(0))
            beta = np.where(alive & (data[at, 12] <= 0), state[at, 7] * k, np.float32(0))
            for component, (i, j) in enumerate(zip(*np.triu_indices(3))):
                rows[at, 11 + component] = beta * n[:, i] * n[:, j]
                if i == j:
                    rows[at, 11 + component] += alpha
        # Republish through the same boundary in both arms, without reassembly.
        full = s.contact.inputs.numpy()
        full[0, slots] = rows
        s.contact.inputs.copy_(full)
        numeric = h.numeric_slots.numpy()
        cap = s.contact.inputs.shape[1]
        count = int(numeric[0, cap])
        old_members = numeric[0, :count].copy()
        live_force = np.any(full[0, old_members, 8:11] != 0, axis=1)
        members = old_members[live_force]
        numeric[0, :len(members)] = members
        numeric[0, cap] = len(members)
        h.numeric_slots.copy_(numeric)
        if not self.enabled and not np.array_equal(old_members, members):
            raise RuntimeError('Native numeric membership unexpectedly contains zero force')
        self.metrics.append(dict(
            outer=self.outer, rows=len(rows), active_rows=int(active.sum()),
            eligible_rows=int(affected.sum()), changed_rows=int(np.count_nonzero(
                np.any(before_force != rows[:, 8:11], axis=1))),
            force_change_norm_sum_N=float(np.linalg.norm(
                rows[:, 8:11] - before_force, axis=1).sum()),
            stiffness_min=float(state[:, 3].min()) if len(state) else None,
            stiffness_max=float(state[:, 3].max()) if len(state) else None,
        ))
        self.save('published')


if __name__ == '__main__':
    main()
