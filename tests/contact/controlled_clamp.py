"""Fixed known-motion clamp diagnostic; only the allowlisted runner executes it."""
import json
import time
import numpy as np
from evidence import ExperimentRecord

DT=1/120
FRAMES=300
SETTLE=120
MOVE=120
DISTANCE=.005
UPPER_MASS=.001
MU=.5


def job_settings(name):
    return name.split('-')[0],(float(name.split('load')[1])/100 if '-load' in name else 0.)


def targets():
    u=np.clip((np.arange(FRAMES+1)-SETTLE)/MOVE,0,1)
    return DISTANCE*(10*u**3-15*u**4+6*u**5)


def build(mu):
    from scenes import box,contact,rectangular_cloth_mesh,shell_mass
    from vertex_lab.model.scene import Model
    from vertex_lab.model.joints import JointModel
    q,tri=rectangular_cloth_mesh((-.015,-.015,.00075),n=7,size=.03)
    mass=shell_mass(q,tri,.16)
    E=8e3;h=.001;nu=.25;B=E*h**3/(12*(1-nu*nu))
    lower=box((.025,.025,.004),1,(0,0,-.004));lower.mode='static'
    upper=box((.025,.025,.004),UPPER_MASS,(0,0,.0055))
    settings=contact(.0005,mu);settings.margin=.0015
    settings.normal_form='fb';settings.force_decay=False
    model=Model.mesh(q,tri,mass=mass,membrane=(E*h/(2*(1+nu)),E*h*nu/(1-nu*nu),0),
        bending=(B,0),bodies=[lower,upper],planes=[],contact=settings,collision_thickness=.0005,
        name='controlled_clamp')
    model.plate_bending(B)
    model=model.with_joints([JointModel(0,1,'prismatic',length_scale=.05,kp=0,kd=0,
        collide_connected=True,name='free_vertical_guide')])
    model.validate()
    return model,mass.numpy()


def run(root,name, *, point_dat=False):
    from run_production_update import verify,write
    from observation import DeviceSeries,InitialObservation
    from support_observation import SupportObservation
    from vertex_lab.solver.runtime import Simulation,SolverSettings
    from vertex_lab.common import runtime as gpu
    from dataclasses import asdict
    plan=json.loads((root/'batch.json').read_text());verify(plan)
    assert name in plan['jobs']
    comparison=plan.get('rigid_comparison',False)
    specimen=name.split('-',1)[0] if comparison else 'cloth'
    law,load=job_settings(name.split('-',1)[1] if comparison else name)
    out=root/name;out.mkdir()
    assert law in ('fb','disabled','minmap','frictionless'), law
    outer=5
    if comparison:
        from rigid_clamp import build_specimen
        model,mass,specimen_ids=build_specimen(specimen,0 if law=='frictionless' else MU)
    else:
        model,mass=build(0 if law=='frictionless' else MU)
        specimen_ids=np.arange(len(mass))
    model.contact.normal_form = 'minmap' if law == 'minmap' else 'fb'
    model.save(out/'model.npz');target=targets()
    with ExperimentRecord(out,[root/'batch.json']) as record:
        sim=Simulation([model],dt=DT,sweeps=outer,gravity=(0,0,-9.81),cache_capacity=16384,
            solver_options=SolverSettings(inner=10,residual_forwarding=True,linesearch=True,
                joint_dat=not comparison,dat_max_passes=8,affine_bodies=True,point_dat=point_dat))
        sim.graph=None;world=sim.worlds[0];solver=sim.solvers[0]
        record.case(name,sim,out/'model.npz')
        record.data.update(diagnostic=None,contact=asdict(model.contact),actual_law=model.contact.normal_form,load_fraction=load)
        pressure_factor=plan.get('pressure_factors',{}).get(name,1.)
        if pressure_factor!=1.:assert plan.get('clamp_pressure') and specimen=='rigid'
        if plan.get('clamp_pressure'):
            record.data.update(pressure_factor=pressure_factor,extra_upper_force_z_N=-(pressure_factor-1)*UPPER_MASS*9.81)
        record.write()
        qs=DeviceSeries(world.position_data,FRAMES+1)
        ps=DeviceSeries(solver.body_transition.data.committed[0],FRAMES+1)
        initial=InitialObservation(solver,FRAMES)
        lower=SupportObservation(solver,model,FRAMES*outer);lower.target=0
        upper=SupportObservation(solver,model,FRAMES*outer)
        upper.target=1
        body_initial=DeviceSeries(solver.body_transition.data.trial,FRAMES)
        body_target=DeviceSeries(solver.body_transition.data.inertia,FRAMES)
        accept=solver.accept
        def capture_initial(reset):
            if reset:
                body_initial.append(solver.body_transition.data.trial)
                body_target.append(solver.body_transition.data.inertia)
            return accept(reset)
        solver.accept=capture_initial
        qs.append(world.position_data);ps.append(solver.body_transition.data.committed[0])
        # Translating frame: BE-discrete acceleration gives an exactly stationary
        # sticking reference. Uniform inertial acceleration acts on all masses.
        velocity=np.r_[0,np.diff(target)/DT]
        acceleration=np.r_[0,np.diff(velocity)/DT]
        gravity=np.tile([0.,0.,-9.81],(FRAMES+1,1)).astype(np.float32)
        gravity[:,0]=-acceleration
        device_gravity=gpu.tensor(gravity)
        # Fixed, mass-distributed opposing traction; no force-history edits.
        r=np.clip((np.arange(FRAMES+1)-SETTLE)/20,0,1)
        fall=np.clip((SETTLE+MOVE-np.arange(FRAMES+1))/20,0,1)
        envelope=(r*r*(3-2*r))*(fall*fall*(3-2*fall))
        capacity=MU*(2*UPPER_MASS+float(mass.sum()))*9.81
        applied=-load*capacity*envelope
        forces=np.zeros((FRAMES+1,*(world.body_force.shape if specimen=='rigid' else world.force.shape)),np.float32)
        if specimen=='rigid':forces[:,2,0]=applied
        else:forces[:,specimen_ids,0]=applied[:,None]*mass[None,:]/mass.sum()
        if pressure_factor!=1.:forces[:,1,2]=-(pressure_factor-1)*UPPER_MASS*9.81
        if plan.get('clamp_pressure'):
            np.savez_compressed(out/'applied-body-forces.npz',values=forces)
        device_forces=gpu.tensor(forces)
        start=time.perf_counter()
        for frame in range(1,FRAMES+1):
            world.gravity.copy_(device_gravity[frame])
            if load:(world.body_force if specimen=='rigid' else world.force).copy_(device_forces[frame])
            sim.step()
            qs.append(world.position_data);ps.append(solver.body_transition.data.committed[0])
        gpu.synchronize();elapsed=time.perf_counter()-start
        init,err=initial.export(model.soft_vertex_count)
        dynamic=[i for i,b in enumerate(model.bodies) if b.mode=='dynamic']
        bi=np.asarray(body_initial);bt=np.asarray(body_target)
        body_initial_error=float(abs(bi[:,:,dynamic]-bt[:,:,dynamic]).max(initial=0))
        assert body_initial_error<1e-8,body_initial_error
        init.update(body_inertial_target=bt,body_initial_error=body_initial_error)
        np.savez_compressed(out/'initial.npz',**init)
        np.savez_compressed(out/'trajectory.npz',q=np.asarray(qs),poses=np.asarray(ps),target_x=target,mass=mass,frame_acceleration=acceleration,applied_tangent_N=applied,specimen_ids=specimen_ids)
        lower.export(out/'lower-support.npz');upper.export(out/'upper-support.npz')
        write(out/'metrics.json',dict(seconds=elapsed,frames=FRAMES,initial_target_max_error_m=err))
    print('COMPLETED',name,elapsed,flush=True)

