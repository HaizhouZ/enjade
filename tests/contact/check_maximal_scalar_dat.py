"""Frozen-input FP64 oracle for a single Cartesian trial factor per body."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
G1 = ROOT / 'results/contact-checks/production-update-001'
FR = ROOT / 'build/checks/grasp-vibration-diagnosis'
FR_MODEL = ROOT / 'build/production-acceptance/franka-combined-thickness/model.npz'


def read(path):
    with np.load(path) as data:
        return dict(data)


def slide_rows(u, du, delta, dx, dy, p, c, n, tol, endpoint):
    # Cramer's rule gives cubic polynomial inequalities for the exact affine
    # frame inverse. Positive mixed monomials are bounded using weighted AM-GM.
    def cross_poly(i,j):
        return np.array([np.cross(u[:,i],u[:,j]),
                         np.cross(du[:,i],u[:,j])+np.cross(u[:,i],du[:,j]),
                         np.cross(du[:,i],du[:,j])])
    cross = cross_poly(1,2)
    det = np.r_[cross @ u[:,0], 0.] + np.r_[0., cross @ du[:,0]]
    assert det[0]+np.minimum(0,det[1:]).sum() > 0
    e = np.maximum(tol/np.sqrt(2),abs(np.linalg.solve(u,delta)[:2]))
    if endpoint:
        trial = np.linalg.solve(u+du,delta+dy-dx)[:2]
        e = np.maximum(e,abs(trial))
    rows, rhs = [], []
    for k in range(2):
        cofactor = cross_poly((k+1)%3,(k+2)%3)
        pure = np.r_[cofactor@delta,0.] - np.r_[0.,cofactor@dx]
        mixed = cofactor@dy
        for sign in (1,-1):
            f = sign*pure-e[k]*det
            g = sign*mixed
            a = np.zeros(n)
            a[p] = f[1]+np.maximum(f[2:],0).sum()
            a[c] = g[0]
            for degree in (1,2):
                coef = max(0.,g[degree])/(degree+1)
                a[p] += degree*coef
                a[c] += coef
            rows.append(a)
            rhs.append(max(0.,-f[0]))  # anchor slack, roundoff at exact equality
    return rows,rhs,(p,c,delta,-dx,dy,u,du,e,'slide')


def joint_rows(model, qa, qt, pos_tol, axis_tol, endpoint=False):
    # Each item is one polynomial in the two adjacent acceptance factors.
    n = len(qa)
    rows, rhs, polys = [], [], []
    for joint in model['joints']:
        p, c = joint['parent'], joint['child']
        assert p >= 0 and c >= 0
        def frame(body, side, state):
            mat = state[body, 3:].reshape(3, 3).T
            pos = state[body, :3] + mat @ joint[side + '_position']
            quat = joint[side + '_quaternion']
            axes = mat @ Rotation.from_quat(np.roll(quat, -1)).as_matrix()
            return pos, axes
        x, u = frame(p, 'parent', qa)
        y, v = frame(c, 'child', qa)
        xt, ut = frame(p, 'parent', qt)
        yt, vt = frame(c, 'child', qt)
        dx, dy, du, dv = xt-x, yt-y, ut-u, vt-v
        zero = np.zeros(3)
        if joint['kind'] == 'revolute':
            parts = [(y-x, -dx, dy, zero, zero, pos_tol/np.sqrt(3), 'position')]
            axes = [2]
        else:
            assert joint['kind'] == 'prismatic'
            extra, limits, poly = slide_rows(u,du,y-x,dx,dy,p,c,n,pos_tol,endpoint)
            rows.extend(extra)
            rhs.extend(limits)
            polys.append(poly)
            parts = []
            axes = range(3)
        for k in axes:
            parts.append((v[:, k]-u[:, k], -du[:, k], dv[:, k], zero, zero,
                          axis_tol/np.sqrt(3), 'axis'))
        for r, gp, gc, qpp, qpc, tol, kind in parts:
            e = np.maximum(tol, abs(r))
            if endpoint:
                e = np.maximum(e, abs(r+gp+gc+qpp+qpc))
            polys.append((p, c, r, gp, gc, qpp, qpc, e, kind))
            for sign in (1, -1):
                a = np.zeros((len(r), n))
                cross = np.maximum(sign*qpc, 0)/2
                a[:, p] = sign*gp + np.maximum(sign*qpp, 0) + cross
                a[:, c] = sign*gc + cross
                rows.extend(a)
                rhs.extend(e-sign*r)
    return csr_matrix(rows), np.array(rhs), polys


def errors(polys, alpha):
    maxima = {'position': 0., 'axis': 0.}
    violations = []
    for p, c, r, gp, gc, qpp, qpc, e, kind in polys:
        x, y = alpha[p], alpha[c]
        if kind == 'slide':
            value = np.linalg.solve(qpp+x*qpc,r+gp*x+gc*y)[:2]
            kind = 'position'
        else:
            value = r + gp*x + gc*y + qpp*x*x + qpc*x*y
        maxima[kind] = max(maxima[kind], float(np.linalg.norm(value)))
        violations.extend(abs(value)-e)
    return dict(**maxima, excess=max(0., max(violations)))


def weights(model, delta):
    out = []
    for body, d in zip(model['bodies'], delta):
        inertia = np.array(body['inertia'])
        moment = np.eye(3)*inertia.trace()/2 - inertia
        mat = d[3:].reshape(3, 3)
        out.append(body['mass']*(d[:3]@d[:3]) + np.sum(mat*(moment@mat)))
    return np.array(out)


def solve(A, b, caps, w, method='highs-ds'):
    scale = np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), abs(b))
    scale[scale == 0] = 1.
    norm = max(w.max(), 1e-30)
    result = linprog(-w/norm, A_ub=A.multiply((1/scale)[:, None]), b_ub=b/scale,
                     bounds=np.column_stack((np.zeros_like(caps), caps)), method=method,
                     options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    assert result.success, result.message
    assert (A@result.x-b).max(initial=0) < 2e-9
    return result.x


def g1_ground(model, qa, qt):
    owners, centers, radii = [], [], []
    for i, body in enumerate(model['bodies']):
        for prim in body['primitives']:
            center = np.array(prim['translation'])
            for sign in ((-1, 1) if prim['kind'] == 'capsule' else (0,)):
                assert prim['kind'] in ('sphere', 'capsule')
                arm = sign*prim['size'][-1]*np.array(prim['rotation'])[:, 2]
                centers.append(center + arm)
                owners.append(i)
                radii.append(prim['size'][0])
    owners, centers, radii = map(np.array, (owners, centers, radii))
    def gap(q):
        axes = q[owners, 5::3]
        return q[owners, 2] + (axes*centers).sum(1) - radii*np.linalg.norm(axes, axis=1)
    g0, gt = gap(qa), gap(qt)
    # Concave true height dominates its endpoint chord for every factor.
    H = np.zeros((len(owners), len(qa)))
    H[np.arange(len(H)), owners] = g0 - gt
    settings = model['contact']
    b = np.maximum(0, settings['dat_gamma']*np.maximum(0, g0-8e-7)-settings['dat_bound_push'])
    return csr_matrix(H), b, gap


def g1(model, qa, qt, tol, axis):
    H, h, gap = g1_ground(model, qa, qt)
    J, j, polys = joint_rows(model, qa, qt, tol, axis)
    w = weights(model, qt-qa)
    caps = np.ones(len(w))
    A, b = vstack([H, J]).tocsr(), np.r_[h, j]
    a = solve(A, b, caps, w)
    ip = solve(A, b, caps, w, 'highs-ipm')
    np.testing.assert_allclose(w@a, w@ip, rtol=1e-7, atol=1e-14)
    root = np.zeros_like(w)
    root[0] = 1
    root_max = solve(A, b, caps, root)[0]
    accepted = qa + a[:, None]*(qt-qa)
    assert (gap(accepted) >= np.minimum(gap(qa), gap(qa)-h)-2e-9).all()
    for t in (0., .5, 1.):
        assert errors(polys, t*a)['excess'] < 2e-9
    return dict(progress=float(w@a/w.sum()) if w.sum() else 1., root_max=float(root_max),
                root_trial_mm=float(1000*np.linalg.norm(qt[0,:3]-qa[0,:3])),
                floor_mm=[float(1000*gap(q).min()) for q in (qa, qt, accepted)],
                anchor=errors(polys, a*0), trial=errors(polys, a*0+1), accepted=errors(polys, a))


def body_axis_weights(model,delta):
    body_count=len(delta)
    energy = np.empty((body_count,3))
    for b, body in enumerate(model['bodies']):
        inertia = np.asarray(body['inertia'])
        second = np.eye(3)*np.trace(inertia)/2-inertia
        dA = delta[b,3:].reshape(3,3)
        energy[b] = body['mass']*delta[b,:3]**2 + np.sum(dA*(second@dA),axis=0)
    assert energy.min() >= -1e-14
    energy = np.maximum(energy,0.)
    total = energy.sum(axis=1,keepdims=True)
    weight = np.divide(energy,total,out=np.full_like(energy,1/3),where=total>0).ravel()
    return weight


def g1_world_rows(scalar_ground,scalar_joints,body_count):
    # The world z row of ABD alone determines the support of a horizontal plane.
    ground = scalar_ground.tocoo()
    H = csr_matrix((ground.data, (ground.row, 3*ground.col+2)), shape=(scalar_ground.shape[0], 3*body_count))
    # Each anchor point or material axis is affine in the three ABD world rows.
    joint = scalar_joints.tocoo()
    J = csr_matrix((joint.data, (joint.row, 3*joint.col + joint.row%3)),
                   shape=(scalar_joints.shape[0], 3*body_count))
    return H,J


def g1_cartesian(model, qa, qt, pos_tol=1e-4, axis_tol=.01):
    """Frozen world-axis ABD hypothesis, with the original equal-owner objective."""
    body_count = len(qa)
    scalar_ground, h, gap = g1_ground(model, qa, qt)
    scalar_joints, bounds, polys = joint_rows(model, qa, qt, pos_tol, axis_tol)
    H,J = g1_world_rows(scalar_ground,scalar_joints,body_count)
    A, rhs = vstack((H,J)).tocsr(), np.r_[h,bounds]
    delta = qt-qa
    weight = body_axis_weights(model,delta)
    scalar = solve(vstack((scalar_ground,scalar_joints)).tocsr(), rhs,
                   np.ones(body_count),np.ones(body_count))
    np.testing.assert_allclose(A @ np.repeat(scalar,3),
                               np.r_[scalar_ground@scalar,scalar_joints@scalar],atol=1e-12)
    x = solve(A,rhs,np.ones(3*body_count),weight)
    assert weight@x+2e-7 >= scalar.sum()
    # Re-evaluate the actual attachment positions, axes and primitive gaps
    # directly from the intermediate body matrices.
    def gram(q):
        m=q[:,3:].reshape(-1,3,3)
        return np.linalg.norm(m@m.transpose(0,2,1)-np.eye(3),axis=(1,2))
    worst=0.
    for step in (0.,.25,.5,.75,1.):
        q=qa + step*delta*np.tile(x.reshape(-1,3),(1,4))
        _,_,actual=joint_rows(model,q,q,pos_tol,axis_tol)
        for before, after in zip(polys,actual):
            assert before[-1] in ('position','axis')
            worst=max(worst,float(np.max(np.abs(after[2])-before[-2])))
        worst=max(worst,float(np.max(gap(qa)-h-gap(q))))
    assert worst < 2e-9
    def stretch(state):
        singular=np.linalg.svd(state[:,3:].reshape(-1,3,3),compute_uv=False)
        return float(np.max(np.abs(singular-1.)))
    return dict(bodies=body_count, variables=len(x), rows=len(rhs),
                worst_length_change_accepted=stretch(q), worst_length_change_trial=stretch(qt),
                worst_length_change_scalar=stretch(qa+scalar[:,None]*delta),
                scalar_progress=float(scalar.mean()), axis_progress=float(weight@x/body_count),
                joint_ground_excess=worst, gram_anchor=float(gram(qa).max()),
                gram_trial=float(gram(qt).max()), gram_accepted=float(gram(q).max()),
                gram_scalar=float(gram(qa+scalar[:,None]*delta).max()))


def g1_live(out, metadata, endpoint=False, historical_floor=False):
    """Two-second G1 drop. Host LP only for the isolated acceptance intervention."""
    os.environ['VERTEX_NATIVE_DIR'] = str(ROOT/'build/native')
    os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT/'build/native/artifacts')
    sys.path.insert(0, str(ROOT/'src'))
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.runtime import Simulation, SolverSettings
    from evidence import ExperimentRecord

    source = G1/'g1-old-joint-penetration-619b-check/model.npz'
    options = SolverSettings(inner=10, residual_forwarding=True, joint_dat=True,
                             dat_max_passes=8, affine_bodies=True)
    def make():
        return Simulation([Model.load(source)], dt=.02, sweeps=20, gravity=(0,0,-9.81),
                          cache_capacity=4096, solver_options=options)
    sim = make()
    joint = sim.solvers[0].joint_acceptance
    assert not joint.has_coverage and not metadata['contact']['self_contact']
    assert np.max(read(source)['collision_thickness']) == 0
    inputs, poses, trace = [], [], []
    def state():
        return joint.rigid.anchor.numpy()[0].astype(float), joint.rigid.trial.numpy()[0].astype(float)
    def observer():
        inputs.append(state())
        native()
    native = joint.solve
    with ExperimentRecord(out, [source]) as record:
        record.case('g1-ground-20x10', sim, source)
        joint.solve = observer
        sim.step()
        observed = sim.worlds[0].body_pose.numpy().copy()
        sim.reset()
        joint = sim.solvers[0].joint_acceptance
        joint.solve = native if joint is native.__self__ else joint.solve
        sim.step()
        np.testing.assert_array_equal(observed, sim.worlds[0].body_pose.numpy())
        baseline = [sim.worlds[0].body_pose.numpy().copy()]
        for _ in range(99):
            sim.step()
            baseline.append(sim.worlds[0].body_pose.numpy().copy())
        np.savez_compressed(out/'joint-reference.npz', poses=baseline)
        sim.reset()
        joint = sim.solvers[0].joint_acceptance
        def publish():
            qa, qt = state()
            if len(trace) == 0:
                for actual, expected in zip((qa,qt), inputs[0]):
                    np.testing.assert_array_equal(actual, expected)
            H,h,gap = g1_ground(metadata,qa,qt)
            component_scale = np.sqrt(3)*1e-6
            pos,axis = (component_scale,component_scale) if historical_floor else (.0001,.01)
            J,j,polys = joint_rows(metadata,qa,qt,pos,axis,endpoint)
            w = weights(metadata,qt-qa)
            A,b = vstack((H,J)).tocsr(),np.r_[h,j]
            a = (np.ones(len(w)) if np.all(A@np.ones(len(w)) <= b)
                 else solve(A,b,np.ones(len(w)),w))
            accepted = (qa+a[:,None]*(qt-qa)).astype(np.float32)
            joint.rigid.anchor[0].copy_(accepted)
            e = errors(polys,a)
            assert e['excess'] < 2e-8
            trace.append(dict(excess=e['excess'],progress=float(w@a/w.sum()) if w.sum() else 1.,
                              floor=float(gap(accepted).min()),pos=e['position'],axis=e['axis'],
                              root=float(a[0]),trial_mm=1000*float(np.linalg.norm(qt[0,:3]-qa[0,:3]))))
        # Analytic plane is the sole contact source on this fixture.
        joint.solve = lambda: None
        joint.call_publish = publish
        for frame in range(100):
            sim.step()
            poses.append(sim.worlds[0].body_pose.numpy().copy())
            if (frame+1)%10 == 0:
                print('G1', frame+1, trace[-1],flush=True)
        np.savez_compressed(out/'poses.npz',poses=poses)
        (out/'trace.json').write_text(json.dumps(trace))
        assert len(trace) == 2100 and len(inputs) == 21


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--g1-live', action='store_true')
    parser.add_argument('--g1-axis-reference', action='store_true',
                        help='Compare the scalar and world-axis ABD LPs on frozen G1 states')
    parser.add_argument('--franka-axis-slides', action='store_true',
                        help='Verify the six-variable prismatic certificate on the recorded lift')
    parser.add_argument('--franka-axis-reference',action='store_true')
    parser.add_argument('--rotation-reference',action='store_true')
    parser.add_argument('--velocity-timing',action='store_true')
    parser.add_argument('--velocity-timing-inputs',type=Path,metavar='NPZ',
                        help='Replay all 21 DAT calls per frame from a G1 input recording')
    parser.add_argument('--velocity-timing-against',type=Path,metavar='LIBRARY',
                        help='Include this earlier velocity solver in the interleaved G1 timing')
    parser.add_argument('--franka-velocity',action='store_true')
    parser.add_argument('--compare-pack',type=Path,action='append',default=[],
                        help='Compare constraint packing libraries on the same frozen Franka geometry')
    parser.add_argument('--save-pivot-input',action='store_true',help='Save matched Franka frozen row arrays for pivot replay')
    parser.add_argument('--franka-pivot-replay',type=Path,help='Replay a saved Franka row pair')
    parser.add_argument('--pivot-library',type=Path,action='append',default=[])
    parser.add_argument('--franka-spatial-reference',action='store_true')
    parser.add_argument("--pivot-owner-columns", action="store_true", help="Replay a saved two-owner row layout as well as its explicit IDs")
    args = parser.parse_args()
    if args.pivot_owner_columns and not args.franka_pivot_replay:
        parser.error("--pivot-owner-columns requires a frozen row replay")
    if args.compare_pack and not args.franka_velocity: parser.error("--compare-pack requires --franka-velocity")
    if args.save_pivot_input and not args.franka_velocity: parser.error("--save-pivot-input requires --franka-velocity")
    if args.pivot_library and not args.franka_pivot_replay: parser.error("--pivot-library requires --franka-pivot-replay")
    if (args.velocity_timing_against or args.velocity_timing_inputs) and not args.velocity_timing:
        parser.error("timing inputs and comparison libraries require --velocity-timing")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = json.loads(str(read(G1/'g1-old-joint-penetration-619b-check/model.npz')['metadata']))
    if args.franka_pivot_replay:
        sys.path.insert(0,str(Path(__file__).with_name("maximal_scalar")))
        from spatial_pivots import replay
        replay(args.franka_pivot_replay,args.pivot_library,out,args.pivot_owner_columns)
        return
    if args.velocity_timing:
        sys.path.insert(0,str(Path(__file__).with_name("maximal_scalar")))
        from velocity_timing import run
        run(out,model,args.velocity_timing_against,args.velocity_timing_inputs)
        return
    if args.franka_spatial_reference or args.franka_velocity:
        if args.franka_velocity:
            sys.path.insert(0,str(Path(__file__).with_name("maximal_scalar")))
        from maximal_scalar.spatial_franka import run
        if args.franka_velocity:
            sys.path.insert(0,str(ROOT/"src"))
            from evidence import ExperimentRecord
            modules = Path(__file__).with_name("maximal_scalar")
            inputs = [modules/name for name in ("spatial_franka.py", "spatial_device.py", "spatial_rotation.py",
                      "spatial_joints.cu", "spatial_components.cuh", "abd_velocity.cuh", "shared_scenes.py", "prediction_time.py", "CMakeLists.txt")]
            inputs += [FR_MODEL, FR/"pairs-1135.npz", FR/"lp-1135-sources.npz", FR/"lp-1135-0.npz",
                       ROOT/"build/checks/point-support/libspatial_simplex.so", modules.parent/"franka_shared_simplex.cu"]
            with ExperimentRecord(out,inputs+args.compare_pack):
                run(out,velocity=True,save_pivot_input=args.save_pivot_input,compare_pack=args.compare_pack)
        else:
            run(out,velocity=False)
        return
    if args.rotation_reference:
        from maximal_scalar.spatial_rotation import blocked_rod, blocked_volume, frozen
        report = {"centerline": blocked_rod(), "finite_bar": blocked_volume(), "g1":{}}
        for path in sorted((G1/'g1-resident-595e-check').glob('f*-c*.npz')):
            q=read(path)
            qa, qt = q['qa'].astype(float), q['qt'].astype(float)
            report["g1"][path.stem] = {"angular": frozen(model,qa,qt),
                                       "common": frozen(model,qa,qt,False),
                                       "bounded_spin": frozen(model,qa,qt,bounded_spin=True)}
        assert report["g1"]
        (out/'rotation.json').write_text(json.dumps(report,indent=2))
        return
    if args.franka_axis_reference:
        from maximal_scalar_franka import axis_frozen
        axis_frozen(out)
        return
    if args.franka_axis_slides:
        from maximal_scalar.axis_joints import frozen_slides
        z=read(FR/'pairs-1135.npz')
        m=json.loads(str(read(FR_MODEL)['metadata']))
        checks=frozen_slides(m,z['anchor'].astype(float),z['trial'].astype(float))
        (out/'slides.json').write_text(json.dumps(checks,indent=2))
        return
    if args.g1_axis_reference:
        cases = {}
        for path in sorted((G1/'g1-resident-595e-check').glob('f*-c*.npz')):
            state=read(path)
            from maximal_scalar.translation_rotation import frozen as translation_reference
            qa,qt=state['qa'].astype(float),state['qt'].astype(float)
            cases[path.stem]=g1_cartesian(model,qa,qt)
            cases[path.stem]['translation_common_matrix']=translation_reference(model,qa,qt)
        assert cases
        (out/'axis-reference.json').write_text(json.dumps(cases,indent=2))
        return
    if args.g1_live:
        g1_live(out, model)
        return
    controls = G1/'g1-resident-595e-check'
    cases = {}
    for path in sorted(controls.glob('f*-c*.npz')):
        z = read(path)
        qa, qt = z['qa'].astype(float), z['qt'].astype(float)
        cases[path.stem] = {str(mm): g1(model,qa,qt,mm/1000,.01) for mm in (.001,.1,1.)}
    target = read(G1/'g1-old-joint-penetration-619b-check/f12-c0.npz')
    for k in ('qa','qt'):
        np.testing.assert_allclose(target[k],read(controls/'f12-c0.npz')[k],atol=1e-7,rtol=0)
    (out/'g1.json').write_text(json.dumps(cases,indent=2))
    from maximal_scalar_franka import frozen
    frozen(out)


if __name__ == '__main__':
    main()
