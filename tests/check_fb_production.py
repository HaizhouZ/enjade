"""Production defaults and shared FB response against the frozen178 candidate."""
from pathlib import Path
import sys, json, argparse
from dataclasses import asdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests'),str(ROOT/'tests/body')]


def main(out, runtime):
    from enjade.common import runtime as gpu
    from enjade.model.scene import Model, ContactSettings
    from check_normal_complementarity import force_probe
    from check_shared_contact_response import check_responses, check_history, check_plane_entry, check_plane_recovery, check_preparation_identity
    out.mkdir(parents=True,exist_ok=False)
    default=ContactSettings()
    assert default.normal_form=='fb' and default.force_decay is False
    assert asdict(ContactSettings(**asdict(default)))==asdict(default)
    legacy=ContactSettings(normal_form='al',force_decay=True)
    try:
        legacy.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("retired AL settings were accepted")
    fixture=ROOT/'results/contact-checks/production-update-001/current-fb-radius-178/formula-check.npz'
    saved=np.load(fixture);x=saved['inputs'];expected=saved['actual'][:,:12]
    inputs=np.zeros((len(x),12),'float32')
    inputs[:,:2]=x[:,:2];inputs[:,2]=x[:,7];inputs[:,3:5]=x[:,2:4];inputs[:,5]=x[:,6]
    inputs[:,6]=.01;inputs[:,7:9]=x[:,4:6];inputs[:,9]=.5;inputs[:,10]=1600
    output=gpu.zeros((len(x),12));force_probe(len(x))(gpu.tensor(inputs),output)
    actual=output.numpy()
    # Frozen TileLang rows use a different compiler. Independently check each
    # physical quantity, then record how many raw floats matched exactly.
    np.testing.assert_allclose(actual[:,:3],expected[:,:3],rtol=2e-5,atol=2e-7)
    np.testing.assert_allclose(actual[:,3:],expected[:,3:],rtol=2e-5,atol=1e-7)
    check_responses();check_history();check_plane_entry();check_plane_recovery();check_preparation_identity()
    result=dict(defaults=asdict(default),candidate178_states=len(x),candidate178_bitwise_equal=bool(np.array_equal(actual,expected)),
                candidate178_exact_floats=int((actual==expected).sum()),
                candidate178_max_force_delta_N=float(abs(actual[:,:3]-expected[:,:3]).max()),
                candidate178_max_curvature_delta_N_per_m=float(abs(actual[:,3:]-expected[:,3:]).max()),
                FB_minmap_history_plane_checks=True,runtime=[])
    if runtime:
        sys.path.insert(0,str(ROOT/'tests/contact'))
        from evidence import ExperimentRecord
        with ExperimentRecord(out,inputs=[__file__]) as record:
            runtime_checks(out,result,record)
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    print('PASS production defaults,frozen responses,FB/minmap and plane/history checks',flush=True)


def runtime_checks(out,result,record):
    from enjade.model.scene import Model
    from check_rigid import box
    from enjade.model.primitive import Primitive
    from enjade.solver.runtime import Simulation,SolverSettings, SimulationCfg
    from enjade.common.fields import Field
    for kind in ('soft','rigid6','abd'):
        for analytic in ((False,) if kind=='soft' else (False,True)):
            for form in ('fb','minmap'):
                kwargs={}
                if kind=='soft':
                    points=[[0,0,.00215],[.01,0,.00215],[0,.01,.00215]];tri=[[0,1,2]]
                    kwargs['collision_thickness']=.00005  # Explicit 0.1mm shell.
                else:
                    points=[];tri=[];body=box(center=(0,0,.0221))
                    if analytic:body.primitives=[Primitive.sphere(.02)]
                    kwargs['bodies']=[body]
                model=Model.mesh(points,tri,planes=[(0,0,1,0)],**kwargs)
                model.contact.normal_form=form
                model.contact.capacity=256
                # Roundtrip verifies stored defaults, not just dataclass construction.
                path=out/f'{kind}-{analytic}-{form}.npz';model.save(path);model=Model.load(path)
                assert model.contact.normal_form==form and not model.contact.force_decay
                sim=Simulation(model, num_envs=2,cfg=SimulationCfg(dt=.01, sweeps=5, solver=SolverSettings(inner=10,linesearch=kind!='rigid6',affine_bodies=kind=='abd')), cache_capacity=4096,
                    )
                sim.graph=None
                record.case(f'{kind}-{analytic}-{form}',sim,path)
                for solver in sim.solvers:
                    header=solver.integration.integers.numpy()
                    assert (header[:,Field.contact_normal_form]==(2 if form=='fb' else 1)).all()
                    assert (header[:,Field.preserve_contact_force]==1).all()
                for _ in range(3):sim.step()
                force=0.
                for world in sim.worlds:assert np.isfinite(world.positions()).all()
                for solver in sim.solvers:
                    state=solver.plane.data.state.numpy()
                    assert np.isfinite(state).all()
                    force+=float(np.abs(state[:,:,2,:]).sum())
                assert force>0,(kind,analytic,form)
                result['runtime'].append(dict(kind=kind,analytic=analytic,form=form,worlds=2,frames=3,normal_force_sum=force))
                print('PASS production plane',result['runtime'][-1],flush=True)
    for form in ('fb','minmap'):
        for kind in ('rigid6','abd'):
            for analytic in (False,True):
                bodies=[box(center=(0,0,.0221)),box('static',center=(0,0,-.02))]
                if analytic:
                    for body in bodies:body.primitives=[Primitive.sphere(.02)]
                model=Model.mesh([],bodies=bodies);model.contact.capacity=256
                model.contact.normal_form=form
                sim=Simulation(model,cfg=SimulationCfg(dt=.01, sweeps=5, solver=SolverSettings(inner=10,linesearch=kind=='abd',affine_bodies=kind=='abd')), cache_capacity=4096,
                    )
                sim.graph=None
                path=out/f'{kind}-pair-{analytic}-{form}.npz';model.save(path)
                record.case(f'{kind}-pair-{analytic}-{form}',sim,path)
                loaded=[];pair_states=[]
                for _ in range(3):
                    sim.step()
                    snapshot=sim.worlds[0].contact_snapshot()
                    assert np.isfinite(snapshot['lam']).all()
                    loaded.append(float(np.abs(snapshot['lam']).sum()))
                    pair_states.append(dict(snapshot={k:v.tolist() for k,v in snapshot.items()},positions=sim.worlds[0].positions().tolist()))
                assert np.isfinite(sim.worlds[0].positions()).all()
                (out/f'{kind}-pair-{analytic}-{form}.json').write_text(json.dumps(pair_states))
                if max(loaded) <= 0:
                    result['failure'] = dict(kind=kind+'-pair', analytic=analytic, live_force_l1=loaded)
                    (out/'audit.json').write_text(json.dumps(result, indent=2))
                assert max(loaded)>0,(kind,analytic,loaded)
                result['runtime'].append(dict(kind=kind+'-pair',analytic=analytic,form=form,frames=3,live_force_l1=loaded))
                print('PASS production pair',result['runtime'][-1],flush=True)
    # The specialized6D search supports articulated analytic trees rather
    # than a free single mesh body. Exercise its actual supported route.
    sys.path.insert(0,str(ROOT/'tests/robot'))
    from check_rigid_linesearch import simulation
    articulated=simulation();articulated.graph=None
    path=out/'articulated.npz';articulated.worlds[0].model.save(path)
    record.case('articulated-plane',articulated,path)
    assert articulated.worlds[0].model.contact.normal_form=='fb'
    for _ in range(3):articulated.step()
    solver=articulated.solvers[0]
    assert np.isfinite(articulated.worlds[0].positions()).all()
    assert np.isfinite(solver.linesearch.stats.numpy()).all()
    result['runtime'].append(dict(kind='rigid6-articulated-plane-search',form='fb',frames=3))
    print('PASS articulated6D analytic plane FB search',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--runtime',action='store_true')
    a=p.parse_args();main(a.output,a.runtime)
