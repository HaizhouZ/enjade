"""Native coupled dynamic Wuji/tetrahedral-ball AL-IPC baseline."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import uipc
from uipc import Engine,Scene,World,view
from uipc.geometry import trimesh as make_mesh,tetmesh,linemesh,label_surface,ground,affine_body
from uipc.constitution import (AffineBodyConstitution,StableNeoHookean,ElasticModuli,
 AffineBodyRevoluteJoint,AffineBodyPrismaticJoint,AffineBodyDrivingRevoluteJoint,
 AffineBodyDrivingPrismaticJoint,AffineBodyRevoluteJointLimit)
def rr(q): return Rotation.from_quat(np.roll(q,-1))
def edge(g,key): return view(g.edges().find(key)).reshape(-1)
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--frames',type=int,default=490);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
src=Path('outputs/wuji-tet/driven-servo-stiff-64').resolve();m=np.load(src/'model.npz');ref=np.load(src/'trajectory.npz');meta=json.loads(str(m['metadata']));bodies=meta['bodies'];joints=meta['joints'];cmd=ref['cmd'];dt=float(ref['dt']);n=int(m['tet_indices'].max())+1;X=m['rest'][:n].astype(float);cells=m['tet_indices'].astype(np.int32);F=m['tri_indices'];asset=next(Path('/home/harper/Documents/project_superdex/assets/bots/hands/wuji_hand2_beta1/right').glob('*.superdex_bot'));limits={j['name']:j for j in json.loads(asset.read_text())['joints']}
cfg=Scene.default_config();cfg['dt']=dt;cfg['gravity']=[[0.],[0.],[-9.81]];cfg['contact']['constitution']='al-ipc';cfg['contact']['d_hat']=.0005;cfg['newton']['semi_implicit']['enable']=0
scene=Scene(cfg);tab=scene.contact_tabular();tab.default_model(.85,1e9)
plane=ground(0.,np.array([0.,0.,1.]));tab.default_element().apply_to(plane);scene.objects().create('ground').geometries().create(plane)
# An immobile remote ABD provides the world side of the vertical wrist guide.
box=trimesh.creation.box(extents=[.001]*3);g=make_mesh(box.vertices,box.faces.astype(np.int32));label_surface(g);AffineBodyConstitution().apply_to(g,1e8,1000.);T=np.eye(4);T[:3,3]=[0,0,10];view(g.transforms())[0]=T;view(g.instances().find('is_fixed'))[:]=1
base=scene.objects().create('world_guide').geometries().create(g)[0]
slots=[];transforms=[];elements=[tab.create(b['name']) for b in bodies];excluded=[]
def digit(name):return name.split('_')[1]
for i in range(len(bodies)):
 for j in range(i,len(bodies)):
  enabled=i!=j and i!=0 and j!=0 and digit(bodies[i]['name'])!=digit(bodies[j]['name'])
  tab.insert(elements[i],elements[j],.85,1e9,enabled)
  if not enabled:excluded.append([i,j])
for i,b in enumerate(bodies):
 g=make_mesh(np.asarray(b['points'],float),np.asarray(b['triangles'],np.int32));label_surface(g);mass=affine_body.from_rigid_body(b['mass'],np.zeros(3),np.asarray(b['inertia']));vol=abs(trimesh.Trimesh(b['points'],b['triangles'],process=False).volume);AffineBodyConstitution().apply_to(g,1e8,mass,vol);T=np.eye(4);T[:3,:3]=rr(b['quaternion']).as_matrix();T[:3,3]=b['translation'];view(g.transforms())[0]=T;elements[i].apply_to(g);slots.append(scene.objects().create(b['name']).geometries().create(g)[0]);transforms.append(T)
transforms=np.array(transforms);kp=np.r_[18000.,np.full(20,2.)]*64;kd=np.r_[120.,np.full(20,.012)]*24;K=kp+kd/dt;q0=cmd[0].copy();js=[];aims=np.zeros(21)
for k,j in enumerate(joints):
 pi,ci=j['parent'],j['child'];Tp=np.eye(4) if pi<0 else transforms[pi];origin=Tp[:3,3]+Tp[:3,:3]@j['parent_position'];axis=Tp[:3,:3]@rr(j['parent_quaternion']).apply([0.,0.,1.]);g=linemesh(np.array([origin,origin+.1*axis]),np.array([[0,1]],np.int32));ms=bodies[ci]['mass']+(1e-6 if pi<0 else bodies[pi]['mass']);cons=AffineBodyPrismaticJoint() if k==0 else AffineBodyRevoluteJoint();cons.apply_to(g,[base if pi<0 else slots[pi]],[slots[ci]],dt*dt*j['stiffness']/ms);drive=AffineBodyDrivingPrismaticJoint() if k==0 else AffineBodyDrivingRevoluteJoint();drive.apply_to(g,dt*dt*K[k]/ms);edge(g,'driving/is_constrained')[:]=1
 if k:
  lim=limits[j['name']];axis_index=int(np.argmax(np.abs(lim['axis'])));AffineBodyRevoluteJointLimit().apply_to(g,float(lim['minLimit'][axis_index]-q0[k]),float(lim['maxLimit'][axis_index]-q0[k]))
 obj=scene.objects().create(j['name']);js.append(obj.geometries().create(g)[0])
 def animate(info,k=k):
  for slot in info.geo_slots():edge(slot.geometry(),'aim_distance' if k==0 else 'aim_angle')[:]=aims[k]
 scene.animator().insert(obj,animate)
ball=tetmesh(X,cells);label_surface(ball);v=X[cells];volume=np.abs(np.linalg.det(np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0],v[:,3]-v[:,0]],axis=2))).sum()/6;rho=float(ref['mass'].sum()/volume);mu,lam,damping=map(float,m['tet_materials'][0]);StableNeoHookean().apply_to(ball,ElasticModuli.lame(lam,mu),rho);tab.default_element().apply_to(ball);bs=scene.objects().create('ball').geometries().create(ball)[0]
engine=Engine('cuda',str(out));world=World(engine);manifest={'source':str(src),'config':cfg,'frames':a.frames,'kp':kp.tolist(),'kd':kd.tolist(),'excluded_body_pairs':excluded,'ball':{'vertices':n,'tets':len(cells),'density':rho,'mu':mu,'lambda':lam,'source_strain_rate_damping':damping,'native_strain_rate_damping':0},'binary_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(uipc.__file__).parent.rglob('*.so')},'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [src/'model.npz',src/'trajectory.npz']},'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/'manifest.json').write_text(json.dumps(manifest,indent=2));world.init(scene);world.retrieve()
if not world.is_valid():raise RuntimeError('Invalid scene initialization')
xs=[];ts=[]
def collect():
 xs.append(bs.geometry().positions().view().reshape(-1,3).copy());ts.append(np.stack([s.geometry().transforms().view()[0].copy() for s in slots]))
def save():np.savez(out/'trajectory.npz',cloth=xs,transforms=ts,faces=F,cells=cells,dt=dt,commands=cmd)
collect();initial=np.concatenate([xs[0]]+[np.asarray(b['points'])@T[:3,:3].T+T[:3,3] for b,T in zip(bodies,ts[0])]);np.testing.assert_allclose(initial,ref['q'][0],atol=1e-7,rtol=0)
for f in range(1,a.frames+1):
 current=np.array([s.geometry().edges().find('distance' if k==0 else 'angle').view().reshape(-1)[0] for k,s in enumerate(js)]);velocity=(cmd[f]-cmd[f-1])/dt;aims[:]=(kp*(cmd[f]-q0)+kd*(current/dt+velocity))/K;start=time.monotonic();world.advance();world.retrieve()
 if not world.is_valid():save();raise RuntimeError(f'Invalid frame {f}')
 collect();measured=np.array([s.geometry().edges().find('distance' if k==0 else 'angle').view().reshape(-1)[0] for k,s in enumerate(js)]);row={'frame':f,'seconds':time.monotonic()-start,'solver':engine.frame_stats(),'ball_zmin':float(xs[-1][:,2].min()),'joint_target':cmd[f].tolist(),'joint_measured':(measured+q0).tolist()}
 with (out/'frames.jsonl').open('a') as file:file.write(json.dumps(row)+'\n')
 if f%10==0 or f==a.frames:save();print('FRAME',f,row,flush=True)
(out/'complete.json').write_text(json.dumps({'frames':a.frames,'physical_acceptance':False}))
