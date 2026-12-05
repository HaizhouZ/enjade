"""Native AL-IPC import of the paper box-impact fixture; no archived code."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import uipc
from uipc import Engine,Scene,World,view
from uipc.geometry import trimesh as make_mesh,label_surface,ground,affine_body
from uipc.constitution import AffineBodyConstitution
from libuipc_cloth_material import apply_reference_cloth
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--frames',type=int,default=200);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
src=Path('outputs/sandwich-material-10kg-7IkRku/100kPa').resolve();model=np.load(src/'model.npz');meta=json.loads(str(model['metadata']));initial=np.load(src/'trajectory.npz')['q'][0].astype(float);F=model['tri_indices'];n=int(F.max())+1;X=model['rest'][:n].astype(float)
cfg=Scene.default_config();cfg['dt']=.01;cfg['gravity']=[[0.],[0.],[-9.81]];cfg['contact']['constitution']='al-ipc';cfg['contact']['d_hat']=.0005;cfg['newton']['semi_implicit']['enable']=0
scene=Scene(cfg);tab=scene.contact_tabular();tab.default_model(meta['contact']['friction'],1e9);floor=tab.create('floor');tab.insert(tab.default_element(),floor,meta['contact']['plane_friction'],1e9);plane=ground(0.,np.array([0.,0.,1.]));floor.apply_to(plane);scene.objects().create('ground').geometries().create(plane)
cloth=make_mesh(X,F.astype(np.int32));label_surface(cloth);thick=float(2*model['collision_thickness'][0]);rho=float(model['particle_mass'][:n].sum()/(trimesh.Trimesh(X,F,process=False).area*thick));mapping=apply_reference_cloth(cloth,model,rho);view(cloth.positions())[:]=initial[:n].reshape(-1,3,1);tab.default_element().apply_to(cloth);cs=scene.objects().create('cloth').geometries().create(cloth)[0];slots=[]
for i,b in enumerate(meta['bodies']):
 g=make_mesh(np.asarray(b['points'],float),np.asarray(b['triangles'],np.int32));label_surface(g);mesh=trimesh.Trimesh(b['points'],b['triangles'],process=False);mass=affine_body.from_rigid_body(b['mass'],np.zeros(3),np.asarray(b['inertia'],float));AffineBodyConstitution().apply_to(g,1e8,mass,abs(mesh.volume));T=np.eye(4);T[:3,:3]=Rotation.from_quat(np.roll(b['quaternion'],-1)).as_matrix();T[:3,3]=b['translation'];view(g.transforms())[0]=T
 assert not np.any(b['velocity']) and not np.any(b['angular_velocity'])
 tab.default_element().apply_to(g);slots.append(scene.objects().create(f'box{i}').geometries().create(g)[0])
engine=Engine('cuda',str(out));world=World(engine);world.init(scene);world.retrieve();manifest={'source':str(src),'config':cfg,'material_mapping':mapping,'body_masses':[b['mass'] for b in meta['bodies']],'cloth_density':rho,'frames':a.frames,'binary_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(uipc.__file__).parent.rglob('*.so')},'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/'manifest.json').write_text(json.dumps(manifest,indent=2));cloth_states=[];poses=[]
def collect():
 cloth_states.append(cs.geometry().positions().view().reshape(-1,3).copy());poses.append(np.stack([s.geometry().transforms().view()[0].copy() for s in slots]))
collect();q=np.concatenate([cloth_states[0]]+[np.asarray(b['points'])@T[:3,:3].T+T[:3,3] for b,T in zip(meta['bodies'],poses[0])]);np.testing.assert_allclose(q,initial,atol=1e-8,rtol=0)
for frame in range(1,a.frames+1):
 start=time.monotonic();world.advance();world.retrieve()
 if not world.is_valid():raise RuntimeError(f'Invalid frame{frame}')
 collect();row={'frame':frame,'seconds':time.monotonic()-start,'solver':engine.frame_stats()}
 with (out/'frames.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 if frame%10==0 or frame==a.frames:
  np.savez(out/'trajectory.npz',cloth=cloth_states,transforms=poses,faces=F,dt=.01);print('FRAME',frame,row['solver'],flush=True)
(out/'complete.json').write_text(json.dumps({'frames':a.frames,'physical_acceptance':False}))
