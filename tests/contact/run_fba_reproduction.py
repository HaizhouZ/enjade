"""Fresh actual SolverFBA, fixed sandwich, observed target initial; no adapters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
FORK = Path('/tmp/newton-pranalabs-fba')
REVISION = '0d6bb6faa7c4a8820176bccad7c26b665ca6b553'
os.environ['VERTEX_NATIVE_DIR'] = str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT/'build/native/artifacts')
sys.path[:0] = [str(FORK), '/tmp/newton-fba-deps', str(ROOT/'src'), str(ROOT/'tests/motosim')]
import numpy as np
import warp as wp
import newton
from scenes import build
from evidence import ExperimentRecord


def host(value):
    return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--contact-warmstart', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Fresh contact-checks output required')
    revision = subprocess.check_output(['git','-C',str(FORK),'rev-parse','HEAD'], text=True).strip()
    if revision != REVISION or subprocess.check_output(['git','-C',str(FORK),'status','--porcelain'], text=True).strip():
        raise RuntimeError('Upstream fork differs from recorded clean revision')
    out.mkdir(parents=True)
    wp.init(); wp.set_device('cuda:0')
    fixture, metadata = build('cloth_sandwich')
    fixture.save(out/'model.npz')
    data = fixture.data
    soft = fixture.soft_vertex_count
    rest = host(fixture.rest)[:soft]
    tri, materials = host(data.tri_indices), host(data.tri_materials)
    settings = dict(iterations=5, stretching_model='neohookean', face_contacts=True,
                    face_contact_edge_radius=0.0, nsn_linear_iterations=10,
                    particle_enable_self_contact=True,
                    particle_self_contact_margin=fixture.contact.margin, contact_warmstart=args.contact_warmstart)
    source_files = list((FORK/'newton').rglob('*.py'))
    baseline_arrays = None; baseline_trajectory = None; summaries = []
    with ExperimentRecord(out, [*source_files, out/'model.npz']) as record:
        record.data.update(experiment='Fresh actual upstream FBA; TARGET initial observed, never changed',
                           upstream_revision=revision, upstream_path=str(FORK),
                           newton_path=newton.__file__, warp_path=wp.__file__, warp_version=wp.__version__,
                           dt=.01, substeps=1, settings=settings, upstream_cases=[])
        record.write()
        for repetition in (1,2):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0,0,-9.81))
            builder.add_cloth_mesh(pos=wp.vec3(0), rot=wp.quat_identity(), scale=1, vel=wp.vec3(0),
                vertices=rest.tolist(), indices=tri.reshape(-1).tolist(), density=.16,
                tri_ke=float(materials[0,0]), tri_ka=float(materials[0,1]), tri_kd=0,
                edge_ke=0, edge_kd=0, particle_radius=fixture.contact.radius)
            builder.particle_mass = host(data.particle_mass)[:soft].tolist()
            builder.tri_poses = host(data.tri_poses).tolist()
            builder.tri_areas = host(data.tri_areas).tolist()
            builder.tri_materials = materials.tolist()
            edges = host(data.edge_indices)
            lookup = {tuple(sorted(edge[2:])):i for i,edge in enumerate(edges)}
            order = [lookup[tuple(sorted(edge[2:]))] for edge in builder.edge_indices]
            builder.edge_indices = edges[order].tolist()
            builder.edge_rest_angle = host(data.edge_rest_angle)[order].tolist()
            builder.edge_rest_length = host(data.edge_rest_length)[order].tolist()
            builder.edge_bending_properties = host(data.edge_bending_properties)[order].tolist()
            for i,(center,half,mass) in enumerate((((0,0,.0055),(.035,.035,.005),5),((.00125,.00125,.08),(.0125,.0125,.0075),.01))):
                body = builder.add_body(xform=wp.transform(wp.vec3(*center),wp.quat_identity()),label=f'box{i}')
                config = newton.ModelBuilder.ShapeConfig(density=float(mass/(8*np.prod(half))),
                    ke=1000000,kd=0,mu=1.5,mu_torsional=0,mu_rolling=0)
                builder.add_shape_box(body,hx=half[0],hy=half[1],hz=half[2],cfg=config)
            builder.add_ground_plane(height=0, cfg=newton.ModelBuilder.ShapeConfig(
                ke=1000000,kd=0,mu=.4,mu_torsional=0,mu_rolling=0))
            builder.color(include_bending=True)
            model = builder.finalize()
            model.soft_contact_ke=1600; model.soft_contact_kd=0; model.soft_contact_mu=1.5
            arrays = {name:host(getattr(model,name)).copy() for name in (
                'particle_q','particle_qd','particle_mass','particle_inv_mass','particle_radius',
                'tri_indices','tri_poses','tri_areas','tri_materials','edge_indices','edge_rest_angle',
                'edge_rest_length','edge_bending_properties','body_q','body_qd','body_mass','body_inertia','gravity')}
            assert all(a.dtype != np.float64 for a in arrays.values())
            if baseline_arrays is None: baseline_arrays=arrays
            else: assert all(np.array_equal(value,baseline_arrays[key]) for key,value in arrays.items())
            np.savez_compressed(out/f'model-{repetition}.npz',**arrays)
            record.data['upstream_cases'].append(dict(repetition=repetition,
                model_arrays={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in arrays.items()},
                soft_contact_ke=model.soft_contact_ke,soft_contact_kd=model.soft_contact_kd,
                soft_contact_mu=model.soft_contact_mu, particle_count=model.particle_count,
                body_mass=model.body_mass.numpy().tolist()))
            record.write()
            solver = newton.solvers.SolverFBA(model, **settings)
            warm_seeds=[]
            if args.contact_warmstart:
                restore=solver._restore_warm_start
                def observe_restore():
                    restore()
                    groups=solver._warm_start_rows()
                    row=dict(call=len(warm_seeds))
                    for name,group,identity in zip(('particle','rigid'),groups[:2],(solver._warm_start.particle,solver._warm_start.rigid)):
                        if group is None:
                            row[name]=dict(count=0,nonzero_seed=0,eligible_identity=0)
                            continue
                        lam,omega,offset,count=group
                        seed=lam.numpy()[offset:offset+3*count].reshape(count,3)
                        eligible=int(np.count_nonzero(identity.unique.numpy()[:count])) if count else 0
                        row[name]=dict(count=int(count),nonzero_seed=int(np.count_nonzero(np.any(seed!=0,axis=1))),eligible_identity=eligible)
                    warm_seeds.append(row)
                solver._restore_warm_start=observe_restore
            solver._get_or_build_lg_iter_graph=lambda dt:None
            local = solver._run_pd_local_phase_eager
            before=[]; free=[]; targets=[]; input_q=[]; input_v=[]; input_f=[]
            def observe_local(n, dt):
                current = solver._x_cur.numpy().copy()
                if len(before)%5==0:
                    target = solver._x_inertia.numpy().copy()
                    assert np.array_equal(current,target), 'FBA initial is not target'
                    targets.append(target)
                before.append(current)
                local(n,dt)
                free.append(solver._x_cur.numpy().copy())
            solver._run_pd_local_phase_eager=observe_local
            pipeline = newton.CollisionPipeline(model,broad_phase='nxn',soft_contact_gap=fixture.contact.margin)
            contacts=pipeline.contacts(); state=model.state(); next_state=model.state(); control=model.control()
            q=[state.particle_q.numpy().copy()]; pose=[state.body_q.numpy().copy()]
            start=time.monotonic()
            for frame in range(200):
                state.clear_forces()
                input_q.append(state.particle_q.numpy().copy());input_v.append(state.particle_qd.numpy().copy());input_f.append(state.particle_f.numpy().copy())
                pipeline.collide(state,contacts)
                solver.step(state,next_state,control,contacts,.01)
                state,next_state=next_state,state
                q.append(state.particle_q.numpy().copy());pose.append(state.body_q.numpy().copy())
                assert np.isfinite(q[-1]).all() and np.isfinite(pose[-1]).all()
                if (frame+1)%20==0:print('repeat',repetition,'frame',frame+1,'elapsed',round(time.monotonic()-start,2),flush=True)
            (out/f'warmstart-seeds-{repetition}.json').write_text(json.dumps(warm_seeds,indent=2))
            assert len(before)==1000 and len(targets)==200
            q=np.asarray(q);pose=np.asarray(pose);targets=np.asarray(targets)
            reconstructed=np.asarray(input_q)+np.float32(.01)*np.asarray(input_v)+np.float32(.01)**2*(np.asarray(input_f)*arrays['particle_inv_mass'][None,:,None]+np.array([0,0,-9.81],np.float32))
            target_error=float(abs(targets-reconstructed).max());assert target_error<1e-7
            np.savez_compressed(out/f'fba-{repetition}.npz',q=q,pose=pose,tri=tri,
                before=before,free=free,target=targets,input_q=input_q,input_v=input_v,input_f=input_f)
            relative=q[:,:,2].astype(float);relative-=relative.mean(axis=1,keepdims=True)
            item=dict(repetition=repetition,frames=200,outers=1000,target_max_error_m=target_error,
                actual_initial_target_bitwise_equal=True,late_range_mm=float(np.ptp(relative[-50:],axis=0).max()*1000),
                late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(relative[-50:],n=2,axis=0)**2))*1000))
            if baseline_trajectory is None:baseline_trajectory=q
            else:item.update(repeat_q_bitwise_equal=np.array_equal(q,baseline_trajectory),repeat_q_max_error_m=float(abs(q-baseline_trajectory).max()))
            summaries.append(item);(out/'metrics.json').write_text(json.dumps(summaries,indent=2));print('RESULT',item,flush=True)


if __name__=='__main__':main()
