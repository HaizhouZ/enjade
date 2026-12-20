"""Native libuipc joints + AL-IPC; no external robot pose projection."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import uipc
from uipc import Engine, Scene, World, view
from uipc.geometry import trimesh as make_mesh, linemesh, label_surface, ground, affine_body
from uipc.constitution import (AffineBodyConstitution, AffineBodyRevoluteJoint,
    AffineBodyPrismaticJoint, AffineBodyDrivingRevoluteJoint,
    AffineBodyDrivingPrismaticJoint, AffineBodyPrismaticJointLimit)
from libuipc_cloth_material import apply_reference_cloth
from libuipc_franka_policy import build_policy


def rr(q):
    return Rotation.from_quat(np.roll(q, -1))


def writable_edges(g, key):
    return view(g.edges().find(key)).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--frames', type=int, default=300, help='Final source frame')
    ap.add_argument('--start-frame', type=int, choices=[0,180], default=0)
    ap.add_argument('--contact-trace', action='store_true')
    ap.add_argument('--contact-probe', type=Path, help='Read-only native AL gradient receiver library')
    ap.add_argument('--tilt-scale', type=float, default=1.0)
    ap.add_argument('--tilt-layer-height', type=float, default=.0012, help='Cloth-layer height used only to compute wrist tilt, metres')
    ap.add_argument('--contact-offset', type=float, default=.0005, help='Global native d_hat in metres; includes cloth self-contact')
    ap.add_argument('--max-outer', type=int, help='Cap native Newton iterations per step')
    ap.add_argument('--min-outer', type=int, default=0, help='Minimum native Newton iterations per step')
    ap.add_argument('--load-feedback', action='store_true')
    ap.add_argument('--along-hem' , action='store_true', help='Use the shared along-hem first-fold controller and calibrated finger gains')
    ap.add_argument('--adaptive-tilt', action='store_true', help='Match sole height difference at each commanded opening')
    ap.add_argument('--robot-only', action='store_true')
    ap.add_argument('--contact', choices=['al-ipc','ipc'], default='al-ipc')
    args = ap.parse_args()
    if args.load_feedback and not (args.contact_probe and args.contact_trace and args.adaptive_tilt and not args.along_hem and not args.start_frame and not args.robot_only and args.contact == "al-ipc"):
        ap.error("Feedback needs flat-start adaptive AL and the raw contact probe")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = Path('outputs/paper-baselines-X8xT7m/timed-default')
    model = np.load(src / 'model.npz')
    meta = json.loads(str(model['metadata']))
    bodies, joints = meta['bodies'], meta['joints']
    pose = np.load(src / 'trajectory.npz')['pose'][0].astype(float)
    commands = np.load(src / 'source-motion.npz')['joint_targets'].copy()
    ctrl, nominal = build_policy(model, meta, commands, tilt_scale=args.tilt_scale, layer_height=args.tilt_layer_height, adaptive_tilt=args.adaptive_tilt, along_hem=args.along_hem)
    dt = 1 / 120
    start_frame = args.start_frame
    if args.frames <= start_frame:
        raise ValueError('End frame must follow initial frame')
    seed_cloth = seed_velocity = seed_transform_velocity = None
    if start_frame:
        reference = np.load(src/'trajectory.npz')
        pair = reference['pose'][start_frame-1:start_frame+1].astype(float)
        matrices = pair[:,:,3:].reshape(-1,3,3).transpose(0,2,1)
        u,_,vh = np.linalg.svd(matrices)
        rotations = (u@vh).reshape(2,-1,3,3)
        pose = pair[-1].copy()
        pose[:,3:] = rotations[-1].transpose(0,2,1).reshape(-1,9)
        seed_cloth = reference['q'][start_frame,:1681].astype(float)
        seed_velocity = (reference['q'][start_frame,:1681]-reference['q'][start_frame-1,:1681])/dt
        omega = (Rotation.from_matrix(rotations[1])*Rotation.from_matrix(rotations[0]).inv()).as_rotvec()/dt
        seed_transform_velocity = np.zeros((len(bodies),4,4))
        seed_transform_velocity[:,:3,3] = (pair[1,:,:3]-pair[0,:,:3])/dt
        for i,w in enumerate(omega):
            W = np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])
            seed_transform_velocity[i,:3,:3] = W@rotations[1,i]
    transforms = np.tile(np.eye(4), (len(bodies), 1, 1))
    transforms[:, :3, :3] = pose[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    transforms[:, :3, 3] = pose[:, :3]
    qinitial = []
    for j in joints:
        p, c = j['parent'], j['child']
        rp = Rotation.from_matrix(transforms[p, :3, :3]) * rr(j['parent_quaternion'])
        rc = Rotation.from_matrix(transforms[c, :3, :3]) * rr(j['child_quaternion'])
        delta = transforms[c,:3,3] + transforms[c,:3,:3] @ j['child_position'] - transforms[p,:3,3] - transforms[p,:3,:3] @ j['parent_position']
        qinitial.append((rp.inv()*rc).as_rotvec()[2] if j['kind']=='revolute' else rp.inv().apply(delta)[2])
    qinitial = np.array(qinitial)
    reference_angles = np.load(src/'motion.npz')['joint_targets'][start_frame,:7] if start_frame else commands[0,:7]
    qinitial[:7] += 2*np.pi*np.round((reference_angles-qinitial[:7])/(2*np.pi))
    cfg = Scene.default_config()
    cfg['dt'] = dt
    cfg['gravity'] = [[0.], [0.], [-9.81]]
    cfg['contact']['constitution'] = args.contact
    if args.contact_offset < 0:
        raise ValueError('Contact offset must be nonnegative')
    cfg['contact']['d_hat'] = args.contact_offset
    cfg['newton']['semi_implicit']['enable'] = 0
    if args.max_outer is not None:
        if args.max_outer < 1:
            ap.error('--max-outer must be positive')
        cfg['newton']['max_iter'] = args.max_outer
    if not 0 <= args.min_outer <= cfg['newton']['max_iter']:
        ap.error('--min-outer must lie between zero and the outer cap')
    cfg['newton']['min_iter'] = args.min_outer
    scene = Scene(cfg)
    tab = scene.contact_tabular()
    tab.default_model(1.6, 1e9)
    robot_contact, floor_contact = tab.create('robot'), tab.create('floor')
    tab.insert(robot_contact, robot_contact, 1.6, 1e9, False)
    tab.insert(robot_contact, floor_contact, .7, 1e9)
    fingers = [tab.create('left_finger'), tab.create('right_finger')]
    for finger in fingers:
        tab.insert(robot_contact, finger, 1.6, 1e9, False)
        tab.insert(finger, finger, 1.6, 1e9, False)
        tab.insert(finger, floor_contact, .7, 1e9)
    tab.insert(fingers[0], fingers[1], 1.6, 1e9, True)
    tab.insert(tab.default_element(), floor_contact, .7, 1e9)
    plane = ground(0., np.array([0., 0., 1.]))
    floor_contact.apply_to(plane)
    scene.objects().create('ground').geometries().create(plane)
    slots = []
    for i, b in enumerate(bodies):
        g = make_mesh(np.asarray(b['points'], float), np.asarray(b['triangles'], np.int32))
        label_surface(g)
        mesh = trimesh.Trimesh(b['points'], b['triangles'], process=False)
        mass = affine_body.from_rigid_body(b['mass'], np.zeros(3), np.asarray(b['inertia'],float))
        AffineBodyConstitution().apply_to(g, 1e8, mass, abs(mesh.volume))
        view(g.transforms())[0] = transforms[i]
        if seed_transform_velocity is not None:
            view(g.instances().find('velocity'))[0] = seed_transform_velocity[i]
        view(g.instances().find('is_fixed'))[:] = int(i == 0)
        (fingers[i-8] if i in (8,9) else robot_contact).apply_to(g)
        slots.append(scene.objects().create(b['name']).geometries().create(g)[0])
    joint_slots = []
    kp = np.array([j['kp'] for j in joints])
    kd = np.array([j['kd'] for j in joints])
    if args.along_hem or args.load_feedback:
        kp[7:] *= 2.
        kd[7:] *= 2.
    K = kp + kd / dt
    for k, j in enumerate(joints):
        p, c = j['parent'], j['child']
        origin = transforms[p,:3,3] + transforms[p,:3,:3] @ j['parent_position']
        axis = transforms[p,:3,:3] @ rr(j['parent_quaternion']).apply([0.,0.,1.])
        g = linemesh(np.array([origin, origin + axis*.1]), np.array([[0,1]],np.int32))
        mass_sum = bodies[p]['mass'] + bodies[c]['mass']
        constitution = AffineBodyRevoluteJoint() if k < 7 else AffineBodyPrismaticJoint()
        constitution.apply_to(g, [slots[p]], [slots[c]], dt*dt*j['stiffness']/mass_sum)
        drive = AffineBodyDrivingRevoluteJoint() if k < 7 else AffineBodyDrivingPrismaticJoint()
        # Native joint drive energy is added directly to the inertial objective.
        # Native prismatic energy contains one squared error for each body's
        # axis. At aligned axes both errors equal the physical slide error.
        axis_terms = 1 if k < 7 else 2
        drive.apply_to(g, dt*dt*K[k]/(axis_terms*mass_sum))
        writable_edges(g, 'driving/is_constrained')[:] = 1
        if k >= 7:
            # URDF bounds are physical joint coordinates; native distance
            # is relative to the imported initial configuration.
            AffineBodyPrismaticJointLimit().apply_to(g, -qinitial[k], .04-qinitial[k])
        joint_slots.append(scene.objects().create(j['name']).geometries().create(g)[0])
    X = model['rest'][:1681].astype(float)
    F = model['tri_indices'].astype(np.int32)
    cloth = make_mesh(X, F)
    label_surface(cloth)
    area = trimesh.Trimesh(X, F, process=False).area
    full_thickness = float(2*model['collision_thickness'][0])
    rho = float(model['particle_mass'][:1681].sum() / (area*full_thickness))
    material_mapping = apply_reference_cloth(cloth, model, rho)
    tab.default_element().apply_to(cloth)
    cloth_slot = None if args.robot_only else scene.objects().create('cloth').geometries().create(cloth)[0]
    if seed_cloth is not None:
        view(cloth_slot.geometry().positions())[:] = seed_cloth.reshape(-1,3,1)
        view(cloth_slot.geometry().vertices().find('velocity'))[:] = seed_velocity.reshape(-1,3,1)
    if args.contact_probe:
        import ctypes
        _probe_library = ctypes.CDLL(str(args.contact_probe.resolve()), mode=ctypes.RTLD_GLOBAL)
    engine = Engine('cuda', str(out))
    world = World(engine)
    runtime_root = Path(uipc.__file__).parent
    manifest = {'config':cfg, 'pyuipc_version':importlib.metadata.version('pyuipc'),
        'source':str(src.resolve()), 'tilt_scale':args.tilt_scale, 'tilt_layer_height':args.tilt_layer_height, 'adaptive_tilt':args.adaptive_tilt, 'load_feedback':args.load_feedback, 'along_hem':args.along_hem, 'start_frame':start_frame, 'end_frame':args.frames, 'initial_state':'common EnJade crease' if start_frame else 'flat', 'dt':dt,  'preload_N_per_finger':2,
        'mass_kg':[b['mass'] for b in bodies], 'robot_self_contact':{'enabled_pairs':[[8,9]], 'other_robot_pairs':False}, 'finger_joint_limits_m':[0.0,0.04], 'finger_joint_limit_strength':1.0, 'robot_only':args.robot_only,
        'cloth_full_thickness':full_thickness, 'cloth_E':1e6, 'cloth_nu':.25,
        'cloth_rho':rho, 'cloth_parameterization':'native NeoHookeanShell with source elastic coefficients', 'material_mapping':material_mapping, 'kp':kp.tolist(), 'kd':kd.tolist(), 'joint_physical_stiffness':[j['stiffness'] for j in joints], 'joint_energy_dt2_scaled':True, 'prismatic_drive_strength_scale':0.5, 'qinitial':qinitial.tolist(),
        'binary_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime_root.rglob('*.so')},
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.contact_probe:
        manifest['contact_probe'] = {'path':str(args.contact_probe.resolve()), 'sha256':hashlib.sha256(args.contact_probe.read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if args.load_feedback:
        from libuipc_franka_policy import LoadFeedback
        feedback = LoadFeedback(model, meta)
    trim = np.zeros(2)
    previous = commands[0].copy()
    if start_frame:
        previous = np.load(src/'motion.npz')['joint_targets'][start_frame].copy()
        trim = (ctrl.fk(previous[:7].astype(float))[1]-ctrl.fk(nominal[start_frame,:7])[1])[:2]
    target = previous.copy()
    command_history = []
    # Animators run after host control sets the targets and before the solve.
    aims = np.zeros(9)
    for k, js in enumerate(joint_slots):
        obj = scene.objects().find(joints[k]['name'])[0]
        def animate(info, k=k):
            for slot in info.geo_slots():
                g = slot.geometry()
                writable_edges(g, 'aim_angle' if k<7 else 'aim_distance')[:] = aims[k]
        scene.animator().insert(obj, animate)
    world.init(scene)
    if not world.is_valid():
        raise RuntimeError('Invalid native scene; inspect sanity report')
    cloth_states, body_states, stats = [], [], []
    def collect():
        T = np.stack([s.geometry().transforms().view()[0] for s in slots])
        body_states.append(T.copy())
        cloth_states.append(X.copy() if cloth_slot is None else cloth_slot.geometry().positions().view().reshape(-1,3).copy())
        return T
    T = collect()
    if args.contact_trace:
        from uipc.core import ContactSystemFeature
        from uipc.geometry import Geometry
        contact_feature = world.features().find(ContactSystemFeature)
        print('CONTACT_TYPES', contact_feature.contact_primitive_types(), flush=True)
        if args.contact_probe and 'AL+RAW' not in contact_feature.contact_primitive_types():
            raise RuntimeError('AL probe not registered')
        offsets = [int(slot.geometry().meta().find('global_vertex_offset').view().reshape(-1)[0]) for slot in slots+[cloth_slot]]
        (out/'vertex-offsets.json').write_text(json.dumps(offsets))
    if seed_cloth is not None:
        assert np.array_equal(cloth_states[0], seed_cloth), 'Initial crease changed at init'
        np.savez(out/'initial-state.npz', cloth=seed_cloth, cloth_velocity=seed_velocity, transforms=transforms, transform_velocity=seed_transform_velocity, previous_command=previous, trim=trim)
    reactions = None
    for frame in range(start_frame+1,args.frames+1):
        target = nominal[frame].copy()
        if 89<=frame<=196:
            rot,pos,_=ctrl.fk(nominal[frame,:7])
            if frame<=180:
                trim=np.clip(trim+dt*np.clip(5*(ctrl.fk(nominal[frame-1,:7])[1][:2]-T[7,:2,3]),-.03,.03),-.018,.018)
            v=np.clip((frame-180)/16,0,1)
            if args.load_feedback:
                if reactions is None:
                    raise RuntimeError("Load feedback requires reactions from the previous frame")
                rot,pos=feedback.correct(frame, rot, pos, target[7:], reactions, dt)
            target[:7]=ctrl.ik(target[:7].astype(float),rot,pos+(1-v*v*(3-2*v))*np.r_[trim,0.])
        velocity=(target-previous)/dt
        previous=target.copy()
        current=np.array([js.geometry().edges().find('angle' if k<7 else 'distance').view().reshape(-1)[0] for k,js in enumerate(joint_slots)])
        gravity_comp=np.zeros(9)
        for k,j in enumerate(joints):
            p=j['parent']; axis=T[p,:3,:3]@rr(j['parent_quaternion']).apply([0.,0.,1.])
            origin=T[p,:3,3]+T[p,:3,:3]@j['parent_position']
            for b in (range(k+1,10) if k<7 else [k+1]):
                weight=bodies[b]['mass']*np.array([0.,0.,-9.81])
                gravity_comp[k]-=axis@(np.cross(T[b,:3,3]-origin,weight) if k<7 else weight)
        preload=np.zeros(9)
        if frame>96:
            preload[7:]=-2*np.clip((.025-max(target[7:]))/(.025-.0003),0,1)
        aims[:]=(kp*(target-qinitial)+kd*(current/dt+velocity)+gravity_comp+preload)/K
        command_history.append(target.copy())
        start=time.monotonic()
        world.advance()
        world.retrieve()
        if not world.is_valid():
            raise RuntimeError(f'Native solver invalid at frame {frame}')
        T=collect()
        if args.contact_trace and frame >= 80:
            if not world.dump():
                raise RuntimeError('Contact history dump failed')
            exported = {}
            for kind in contact_feature.contact_primitive_types():
                geo = Geometry()
                contact_feature.contact_gradient(kind, geo)
                if geo.instances().size():
                    exported[kind+'_i'] = geo.instances().find('i').view().copy()
                    exported[kind+'_grad'] = geo.instances().find('grad').view().copy()
            if args.contact_probe:
                world.retrieve()
                after = np.stack([s.geometry().transforms().view()[0] for s in slots])
                if not np.array_equal(T, after) or not np.array_equal(cloth_states[-1], cloth_slot.geometry().positions().view().reshape(-1,3)):
                    raise RuntimeError('Contact export changed retrieved state')
            if args.load_feedback and 88 <= frame <= 195:
                ids = exported["AL+RAW_i"].reshape(-1)
                vertical = -exported["AL+RAW_grad"].reshape(-1,3)[:,2] / dt**2
                reactions = np.array([vertical[(ids>=offsets[i]) & (ids<offsets[i+1])].sum() for i in (8,9)])
            np.savez(out/f'contact-{frame}.npz', **exported)
        fs=engine.frame_stats()
        measured=np.array([js.geometry().edges().find('angle' if k<7 else 'distance').view().reshape(-1)[0] for k,js in enumerate(joint_slots)])
        stats.append({'frame':frame,'native_frame':frame-start_frame,'seconds':time.monotonic()-start,'solver':fs, 'joint_target':target.tolist(), 'joint_measured':(measured+qinitial).tolist(), 'joint_aim':aims.tolist(), 'servo_force':(K*(aims-measured)).tolist()})
        with (out/'frames.jsonl').open('a') as f:
            f.write(json.dumps(stats[-1])+'\n')
        if frame%10==0 or frame==args.frames:
            np.savez(out/'trajectory.npz',cloth=cloth_states,transforms=body_states,commands=command_history,faces=F,dt=dt,start_frame=start_frame)
            print('FRAME',frame,'zmax',cloth_states[-1][:,2].max(),'joints',current[-2:],'stats',fs,flush=True)
    if args.load_feedback:
        np.savetxt(out/'feedback.csv', feedback.history, delimiter=',')
    (out/'complete.json').write_text(json.dumps({'frames':args.frames,'physical_acceptance':False}))

if __name__=='__main__':
    main()
