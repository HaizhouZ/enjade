"""Authorized upstream FBA versus native pure hanging cloth, no contacts."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'build/reference/newton-0d6bb6faa7c4a8820176bccad7c26b665ca6b553'
os.environ['VERTEX_NATIVE_DIR'] = str(ROOT / 'build/native')
os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT / 'build/native/artifacts')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--backend', choices=['prepare', 'vertex', 'fba'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--fixture', type=Path)
    ap.add_argument('--young', type=float, default=1e6)
    ap.add_argument('--primal', action='store_true')
    ap.add_argument('--observe-primal', action='store_true')
    ap.add_argument('--bulk-low-modes', type=int, default=0)
    a = ap.parse_args()
    if a.bulk_low_modes and not a.primal:ap.error('bulk low space requires --primal')
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import numpy as np
    if a.backend == 'prepare':
        sys.path.insert(0, str(ROOT / 'src'))
        from vertex_lab.model.cloth import rectangular_cloth_mesh
        from vertex_lab.model.materials import ShellMaterial
        from vertex_lab.model.scene import ContactSettings
        q, tri = rectangular_cloth_mesh((0, 0, 0), n=41, size=.37)
        q = q.numpy().astype(np.float32)
        tri = tri.numpy().astype(np.int32)
        pins = np.flatnonzero(q[:, 1] == q[:, 1].max()).astype(np.int32)
        mat = ShellMaterial(young=a.young, poisson=.25, thickness=.0002,
                            density=800, bending_modulus=3.5555549402488396e-5)
        model = mat.create_model(q, tri, pinned_vertices=pins,
                    contact=ContactSettings(self_contact=False), name='fba-cloth-compare')
        model.save(out / 'model.npz')
        mass = model.data.particle_mass.numpy()
        np.savez_compressed(out / 'input.npz', q=q, tri=tri, pins=pins, mass=mass)
        (out / 'settings.json').write_text(json.dumps(dict(
            young=a.young, poisson=.25, thickness=.0002, density=800,
            mu=a.young*.0002/(2*1.25), lam=a.young*.0002*.25/(1-.25**2),
            bending=mat.bending_rigidity, damping=0, dt=1/120, frames=120,
            gravity=[0, -9.81, 0], outer=5, inner=10,
            mass=float(mass.astype(float).sum()), vertices=len(q), triangles=len(tri),
        ), indent=2))
        return
    fixture = a.fixture.resolve()
    cfg = json.loads((fixture/'settings.json').read_text())
    inp = np.load(fixture/'input.npz')
    q, tri, pins, mass = (inp[k] for k in ['q','tri','pins','mass'])
    timings = []
    start = time.perf_counter()
    if a.backend == 'vertex':
        sys.path.insert(0, str(ROOT/'src'))
        from vertex_lab.model.scene import Model
        from vertex_lab.solver.runtime import Simulation, SolverSettings
        from evidence import ExperimentRecord
        model = Model.load(fixture/'model.npz')
        sim = Simulation([model], dt=cfg['dt'], sweeps=5, substeps=1,
                         gravity=tuple(cfg['gravity']), cache_capacity=262144,
                         solver_options=SolverSettings(inner=10, linesearch=True,
                             residual_forwarding=True, dat_max_passes=8))
        w = sim.worlds[0]
        np.testing.assert_array_equal(w.positions(), q)
        init_time = time.perf_counter()-start
        with ExperimentRecord(out, [fixture/'model.npz', fixture/'input.npz', fixture/'settings.json']) as rec:
            rec.case('pure-cloth-native', sim, fixture/'model.npz')
            qs, vs = [w.positions().copy()], [w.velocities().copy()]
            for _ in range(cfg['frames']):
                begin = time.perf_counter(); sim.step()
                timings.append(time.perf_counter()-begin)
                qs.append(w.positions().copy()); vs.append(w.velocities().copy())
            np.savez_compressed(out/'trajectory.npz', q=qs, v=vs)
            info = dict(cfg, backend='vertex', init_seconds=init_time, seconds=timings,
                        actual_solver=dict(outer=5, inner=10, residual_forwarding=True,
                                           linesearch=True, dat_max_passes=8))
            (out/'timing.json').write_text(json.dumps(info, indent=2))
    else:
        sys.path.insert(0, str(UPSTREAM))
        import warp as wp
        import newton
        from newton.solvers import SolverFBA
        sources = {str(p.relative_to(UPSTREAM)):digest(p) for p in (UPSTREAM/'newton').rglob('*.py')}
        wp.init(); wp.set_device('cuda:0')
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=tuple(cfg['gravity']))
        b.add_cloth_mesh(pos=wp.vec3(0), rot=wp.quat_identity(), scale=1., vel=wp.vec3(0),
                        vertices=[wp.vec3(*x.tolist()) for x in q], indices=tri.ravel().tolist(),
                        density=cfg['density']*cfg['thickness'], tri_ke=cfg['mu'], tri_ka=cfg['lam'],
                        tri_kd=0., edge_ke=cfg['bending'], edge_kd=0.)
        m = b.finalize()
        m.particle_mass.assign(mass)
        inv = 1/mass; inv[pins]=0
        m.particle_inv_mass.assign(inv)
        np.testing.assert_array_equal(m.particle_q.numpy(),q)
        np.testing.assert_array_equal(m.tri_indices.numpy().reshape(-1,3),tri)
        np.testing.assert_array_equal(m.particle_mass.numpy(),mass)
        solver = SolverFBA(m, iterations=5, stretching_model='neohookean', pin_stiffness=1e12)
        local_sources={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(__file__).with_name('fba_primal_adapter.py'),Path(__file__).with_name('fba_primal_reference.py'),Path(__file__).with_name('fba_bulk_low_space.py')]}
        adapter=None
        if a.primal or a.observe_primal:
            from fba_primal_adapter import Adapter
            adapter=Adapter(solver,out,enabled=a.primal,bulk_low_modes=a.bulk_low_modes)
        s0,s1=m.state(),m.state()
        solver.set_pin_targets(q)
        wp.synchronize(); init_time=time.perf_counter()-start
        qs,vs=[s0.particle_q.numpy()],[s0.particle_qd.numpy()]
        for _ in range(cfg['frames']):
            begin=time.perf_counter()
            if adapter is not None:adapter.reset_step()
            s0.clear_forces(); solver.step(s0,s1,None,None,cfg['dt']); wp.synchronize()
            timings.append(time.perf_counter()-begin)
            s0,s1=s1,s0
            qs.append(s0.particle_q.numpy());vs.append(s0.particle_qd.numpy())
        np.savez_compressed(out/'trajectory.npz',q=qs,v=vs)
        if adapter is not None:adapter.export()
        info=dict(cfg, backend='fba', init_seconds=init_time, seconds=timings,
                  actual_solver=dict(iterations=5, stretching_model='neohookean', pin_stiffness=1e12),
                  tri_gauge=np.asarray(solver._tri_gauge).tolist(), warp=wp.__version__)
        info['primal']=a.primal
        info['bulk_low_modes']=a.bulk_low_modes
        (out/'timing.json').write_text(json.dumps(info,indent=2))
        assert sources=={str(p.relative_to(UPSTREAM)):digest(p) for p in (UPSTREAM/'newton').rglob('*.py')}
        assert local_sources=={k:digest(ROOT/k) for k in local_sources}
        (out/'provenance.json').write_text(json.dumps(dict(
            local_sources=local_sources,commit=UPSTREAM.name.removeprefix('newton-'),sources=sources,
            runner_sha256=digest(__file__),fixture_sha256=digest(fixture/'input.npz'),
            newton_file=newton.__file__),indent=2))
    assert np.isfinite(qs).all() and np.isfinite(vs).all()
    print(json.dumps({'backend':a.backend, 'young':cfg['young'], 'frames':len(qs)-1,
                     'advance_seconds_excluding_first':sum(timings[1:]),
                     'max_pin_error_m':float(np.max(np.abs(np.asarray(qs)[:,pins]-q[pins])))}))


if __name__ == '__main__':
    main()
