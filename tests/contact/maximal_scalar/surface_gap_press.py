"""Dead-load press using the original cloth, pad sole and unmodified velocity DAT."""
import argparse
from inspect import getclosurevars
import json
from pathlib import Path

import numpy as np
from shared_scenes import fr, gpu, Field
from run_franka_gpu import SOURCE
from evidence import ExperimentRecord
from point_support import search_kernels
from velocity_mesh import VelocityMesh
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.scene import ContactSettings
from cutlass.cute.runtime import load_module

ROOT = Path(__file__).resolve().parents[3]
PLANE = ROOT/'build/checks/surface-gap-press/surface_gap_plane.so'
LIB = ROOT/'build/checks/point-support/libvelocity_mesh.so'


def fixture(law, sheet):
    with np.load(SOURCE/'model.npz') as a:
        mesh = a['tri_indices']
        ns = int(mesh.max()) + 1
        q = a['rest'][:ns].copy()
        q -= q.mean(0, dtype=np.float64)
        q[:,2] = .00065
        ids = np.flatnonzero(a['vertex_body']==8)[-8:]
        p = a['rest'][ids].astype(float)
        p -= p.mean(0)
        triangles = a['surface_tri_indices']
        faces = triangles[np.isin(triangles,ids).all(1)] - ids[0]
        assert len(faces)==12
        mass = 12./9.81
        size = np.ptp(p,axis=0)
        inertia = np.diag(mass*(sum(size**2)-size**2)/12.)
        pad = BodyModel(p,faces,mass,inertia,translation=(0.,0.,.0015-p[:,2].min()),name='panda_leftfinger_pad')
        contact = ContactSettings(**json.loads(str(a['metadata']))['contact'])
        contact.normal_form = law
        contact.capacity = 16384
        m = fr.Model.mesh(q,mesh,mass=a['particle_mass'][:ns],membrane=a['tri_materials'][0,:3],
            bending=a['edge_bending_properties'][0],planes=a['planes'],contact=contact,
            bodies=[pad],collision_thickness=.0001,name='pad_press')
        m.data.edge_bending_properties = gpu.tensor(a['edge_bending_properties'])
        if not sheet:
            moved=m.rest.numpy()
            moved[:ns,0]+=1.
            m.rest=gpu.tensor(moved)
        return m


def physical_gap(s, plane_library=PLANE):
    complete = s.complete
    plane = s.plane.data.table
    assert plane.shape[1]==1 and s.outer_finish_call is None
    radius_plane = plane[0,0,3:4]
    geometric_plane = plane[0,0,7:8]
    def use_surface():
        radius_plane.copy_(geometric_plane)
    for name in ('prediction','prediction_continue'):
        build, predict = getattr(complete,name)
        setattr(complete,name,(build,use_surface,predict))
    module = load_module(str(plane_library))
    for attr,key in [('prediction_complete','prediction'),('prediction_complete_continue','continued'),('anchor_complete','outer')]:
        old = getattr(complete,attr)
        new = gpu.BoundLaunch(module[key],*old._arguments)
        setattr(complete,attr,new)
        if key=='outer':
            assert old in s.dual_calls
            s.dual_calls = tuple(new if x is old else x for x in s.dual_calls)
    # Only the two geometry publication stages consume the replacement settings.
    # Admission, candidate search and DAT retain the original settings tensor.
    settings = s.integration.settings
    assert abs(settings[0,0].item()-.0005)<1.e-10
    force = settings.clone()
    force[0,0:1].zero_()
    old_arg, new_arg = settings.as_cute(1),force.as_cute(1)
    calls = []
    for schedule in s.refresh_calls:
        stages=list(schedule)
        for i in (3,5):
            bound=getclosurevars(stages[i]).nonlocals['bound']
            args=list(bound._arguments)
            args[args.index(old_arg)] = new_arg
            stages[i]=gpu.BoundLaunch(bound._function,*args)
        calls.append(tuple(stages))
    s.refresh_calls=tuple(calls)
    return module,force


def cloth_fb_gap(s, directory):
    module, settings = physical_gap(s, directory / "any.so")
    for name in ("prediction", "prediction_continue"):
        build, reset, predict = getattr(s.complete, name)
        setattr(s.complete, name, (build, reset, gpu.BoundLaunch(module["predict_planes"], *predict._arguments)))
    schedules = []
    for schedule in s.refresh_calls:
        stages = list(schedule)
        for i, key in ((3, "response_publish_fused"), (5, "response_birth")):
            stages[i] = gpu.BoundLaunch(module[key], *stages[i]._arguments)
        schedules.append(tuple(stages))
    s.refresh_calls = tuple(schedules)

    plane_radius = s.plane.data.table[0, 0, 3:4]
    def cloth_plane(call):
        def assemble(*args):
            plane_radius.fill_(0.0005)
            call(*args)
            plane_radius.fill_(0.0)
        return assemble
    for name in ("call_material", "call_contact"):
        if hasattr(s.assembly, name):
            setattr(s.assembly, name, cloth_plane(getattr(s.assembly, name)))

    recovery = load_module(str(directory / "recovery.so"))
    calls = list(s.contact_recovery.calls)
    bound = getclosurevars(calls[-1]).nonlocals["bound"]
    calls[-1] = gpu.BoundLaunch(recovery["planes"], *bound._arguments)
    s.contact_recovery.calls = tuple(calls)
    return module, settings, recovery


def bind_ordered_plane(s, model, module):
    soft = model.soft_vertex_count
    thickness = np.asarray(model.data.collision_thickness)[:soft]
    if thickness.size and (not np.all(thickness == thickness[0]) or thickness[0] <= 0):
        raise ValueError("Ordered pad press requires a uniformly thick shell")
    layer = float(2 * thickness[0]) if thickness.size else np.finfo(np.float32).max
    i, p = s.integration, s.plane.data
    args = (i.anchor.as_cute(2), i.trial.as_cute(2), i.integers.as_cute(1),
            i.scalars.as_cute(1), i.status.as_cute(1), p.active.as_cute(2), p.counts.as_cute(0),
            p.depth.as_cute(2), p.previous_normals.as_cute(2), p.recovered.as_cute(3),
            p.state.as_cute(3), p.table.as_cute(2), layer, soft)
    initial = gpu.BoundLaunch(module['admit_initial'], *args)
    outer = gpu.BoundLaunch(module['admit_outer'], *args)
    accept = s.accept

    def accept_and_admit(reset):
        accept(reset)
        (initial if reset else outer)()
    s.accept = accept_and_admit


def run(out,law,sheet,real,frames,audit_rejection=False,ordered_plane=False):
    out.mkdir(parents=True,exist_ok=False)
    m = fixture(law,sheet)
    m.save(out/'model.npz')
    m = fr.Model.load(out/'model.npz')
    plane_library = PLANE.with_name("ordered_plane.so") if ordered_plane else PLANE
    policy = "ordered_plane.patch" if ordered_plane else "surface_gap_plane.patch"
    sources = [__file__, SOURCE/'model.npz', LIB, plane_library, Path(__file__).with_name(policy)]
    if ordered_plane:
        sources.append(Path(__file__).with_name('ordered_plane.py'))
    with ExperimentRecord(out,sources) as rec:
        with search_kernels(LIB.parent,'body_box_support'):
            sim=fr.Simulation([m],dt=1/120,sweeps=5,gravity=(0,0,-9.81),cache_capacity=16384,
                  solver_options=fr.SolverSettings(inner=10,linesearch=True,residual_forwarding=True,dat_max_passes=8,affine_bodies=True))
        rec.case('dead-load-pad',sim,out/'model.npz')
        s=sim.solvers[0]
        lp=VelocityMesh(s,m,LIB)
        s.dat._refine=lp.refine
        bindings=physical_gap(s,plane_library) if real else None
        if ordered_plane:
            bind_ordered_plane(s,m,bindings[0])
        points = m.bodies[0].points.astype(float)
        def height(pose):
            q=pose.numpy()[0,0].astype(float)
            return (q[:3]+points@q[3:].reshape(3,3))[:,2].min()*1000
        ns=m.soft_vertex_count
        trace=[]
        history=s.contact.history
        body=s.body_transition.data
        accept=s.accept
        def inspect(reset):
            trial=height(body.trial)
            anchor=height(body.anchor)
            accept(reset)
            trace.append((frame,len(trace)%6,anchor,trial,height(body.anchor)))
        failure = None
        def checked(stage, name):
            def call():
                nonlocal failure
                stage()
                code=int(s.integration.status[0,2].item())
                if code and failure is None:
                    failure=dict(frame=frame,outer=len(trace)%6,stage=name,code=code,
                                 simplex=lp.simplex.stats.numpy().tolist())
                    if audit_rejection and name=='shared simplex':
                        # Read the rejected input before another outer changes it. The existing
                        # independent audit raises on a rejected GPU result after saving its LP.
                        lp.output=out
                        try:
                            lp.audit(s,out,len(trace)%6)
                        except ValueError:
                            if not (out/'failed-step.npz').is_file():
                                raise
                    c=s.dat.candidates
                    h=c.I.numpy()[0]
                    n=min(int(h[Field.candidate_count]),c.Geometry.shape[1])
                    start=h[Field.dat_candidates]
                    nv=len(m.rest)
                    np.savez_compressed(out/'rejected.npz',pairs=h[start:start+5*n].reshape(n,5),
                        coeff=c.Coefficients[0,:n].numpy(),geometry=c.Geometry[0,:n].numpy(),
                        counts=s.integration.status.numpy(), anchor=s.integration.anchor.numpy()[0],
                        reference=s.integration.scalars[0,h[Field.reference]:h[Field.reference]+3*nv].numpy().reshape(nv,3))
            return call
        if sheet:
            for reset, stages in s.dat.search.items():
                s.dat.search[reset]=tuple(checked(stage,'DAT search '+str(i)) for i,stage in enumerate(stages))
            s.dat._refine=checked(s.dat._refine,'shared simplex')
            s.refresh_calls=tuple(tuple(checked(fn,'contact refresh '+str(i)) for i,fn in enumerate(stages))
                                  for stages in s.refresh_calls)
        s.accept=inspect
        rows=[]
        sim.graph=None
        for frame in range(1,frames+1):
            try:
                sim.step()
            except (RuntimeError,FloatingPointError) as error:
                if not int(s.integration.status[0,2].item()):
                    raise
                if failure is None:
                    failure=dict(frame=frame,outer=None,stage='frame',code=int(s.integration.status[0,2].item()))
                failure['message']=str(error)
                break
            plane=s.plane.data
            plane_force=plane.state[0,ns:,2,0].numpy()*plane.active[0,ns:,0].numpy()
            slots=history.rows[0,:int(history.control[0,1].item())].numpy()
            slots=slots[slots>=0]
            if len(slots):
                ids=history.ids[0].numpy()[:,slots].T
                w=history.weights[0].numpy()[:,slots].T
                state=history.state[0].numpy()[slots]
                share=(w*(ids>=ns)).sum(1)
                mesh_force=np.sum(share*state[:,2],dtype=float)
                pad_slots=np.abs(share)>0
                rho=history.data[0,15].numpy()[slots][pad_slots]
                if rho.size:
                    np.testing.assert_allclose(rho,.0001 if real else .0006,atol=2e-8)
            else:
                mesh_force=0.
            active=int(plane.active[0,ns:,0].numpy().sum())
            z=height(body.anchor)
            accepted=s.integration.positions[0,ns:].numpy()[:,2].min()*1000
            np.testing.assert_allclose(z,accepted,atol=.00003)
            hp=float(plane.table[0,0,3].item())
            assert abs(hp-(0. if real else .0005))<1e-9
            rows.append((frame,z,float(plane_force.sum()),mesh_force,active))
        assert len(trace)==6*(len(rows)+int(failure is not None))
        np.savetxt(out/'frames.csv',rows,delimiter=',',header='frame,height_mm,pad_plane_N,cloth_pad_vertical_N,active_pad_plane_vertices',comments='')
        np.savetxt(out/'dat.csv',trace,delimiter=',',header='frame,outer,anchor_mm,trial_mm,accepted_mm',comments='')
        a=np.array(rows)[-min(120,frames):]; t=np.array(trace)[:6*len(rows)][-6*len(a):].reshape(len(a),6,-1)
        f=a[:,2]+a[:,3]
        stats=dict(law=law,sheet=sheet,physical_gap=real,frames=len(rows),requested_frames=frames,failure=failure,tail=len(a),height_mm=a[:,1].mean(),height_range_mm=np.ptp(a[:,1]),
            force_N=f.mean(),min_N=f.min(),max_N=f.max(),std_N=f.std(),zero_frames=int((f<1e-5).sum()),
            last_outer_cut_um=np.mean((t[:,-1,4]-t[:,-1,3])*1000),
            last_outer_abs_max_um=np.max(abs(t[:,-1,4]-t[:,-1,3]))*1000,
            accepted_minus_trial_mean_um=((t[:,:,4]-t[:,:,3]).mean(axis=0)*1000).tolist())
        (out/'result.json').write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--law',choices=('fb','minmap'))
    p.add_argument('--replay-lp',type=Path)
    p.add_argument('--library',type=Path,default=LIB)
    p.add_argument('--sheet',action='store_true')
    p.add_argument('--true-gap',action='store_true')
    p.add_argument('--ordered-plane',action='store_true',help='Publish rigid pad–plane force rows on the accepted geometry below one layer thickness')
    p.add_argument('--audit-rejection',action='store_true')
    p.add_argument('--frames',type=int,default=300)
    a=p.parse_args()
    if a.replay_lp:
        from press_pivot_replay import replay
        a.output.mkdir(parents=True,exist_ok=False)
        result=replay(a.replay_lp,a.library.resolve())
        (a.output/'replay.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    else:
        if not a.law or a.library!=LIB:
            p.error('A simulation requires --law and the configured pad press library')
        if a.ordered_plane and not a.true_gap:
            p.error("--ordered-plane requires --true-gap")
        run(a.output,a.law,a.sheet,a.true_gap,a.frames,a.audit_rejection,a.ordered_plane)
