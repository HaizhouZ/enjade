"""Native AL-IPC tilted free cloth; vary only uniform initial falling speed."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import uipc
from uipc import Engine,Scene,World,view
from uipc.geometry import trimesh as make_mesh,label_surface,ground
from libuipc_cloth_material import apply_reference_cloth
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--speed',type=float,default=0);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
src=Path('outputs/paper-baselines-X8xT7m/timed-default/model.npz').resolve();m=np.load(src);F=m['tri_indices'].astype(np.int32);n=int(F.max())+1;X=m['rest'][:n].astype(float);R=Rotation.from_euler('y',45,degrees=True).as_matrix();X=(X-X.mean(0))@R.T;X[:,2]+=.02-X[:,2].min();dt=1/120;frames=180
cfg=Scene.default_config();cfg['dt']=dt;cfg['gravity']=[[0.],[0.],[-9.81]];cfg['contact']['constitution']='al-ipc';cfg['contact']['d_hat']=.0005;cfg['newton']['semi_implicit']['enable']=0
scene=Scene(cfg);tab=scene.contact_tabular();tab.default_model(1.6,1e9);floor=tab.create('table');tab.insert(tab.default_element(),floor,.7,1e9);g=ground(0.,np.array([0.,0.,1.]));floor.apply_to(g);scene.objects().create('table').geometries().create(g)
g=make_mesh(X,F);label_surface(g);thickness=float(m['collision_thickness'][0]*2);rho=float(m['particle_mass'][:n].sum()/(trimesh.Trimesh(X,F,process=False).area*thickness));mapping=apply_reference_cloth(g,m,rho);tab.default_element().apply_to(g)
v=view(g.vertices().find('velocity'));zero_control=bool(np.array_equal(v,np.zeros_like(v)));assert zero_control;v[:]=np.array([0.,0.,-a.speed]).reshape(1,3,1);cs=scene.objects().create('cloth').geometries().create(g)[0]
manifest={'source':str(src),'config':cfg,'frames':frames,'dt':dt,'initial_downward_speed':a.speed,'tilt_degrees':45,'lowest_initial_z':.02,'vertices':n,'material_mapping':mapping,'density':rho,'zero_velocity_matches_native_default':zero_control,'binary_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(uipc.__file__).parent.rglob('*.so')},'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/'manifest.json').write_text(json.dumps(manifest,indent=2));np.savez(out/'initial-state.npz',positions=X,velocity=np.broadcast_to([0,0,-a.speed],X.shape),faces=F)
engine=Engine('cuda',str(out));world=World(engine);world.init(scene);world.retrieve();assert world.is_valid();xs=[cs.geometry().positions().view().reshape(-1,3).copy()];np.testing.assert_array_equal(xs[0],X)
for f in range(1,frames+1):
 t=time.monotonic();world.advance();world.retrieve()
 if not world.is_valid():raise RuntimeError(f'Invalid frame {f}')
 x=cs.geometry().positions().view().reshape(-1,3).copy();xs.append(x);row={'frame':f,'seconds':time.monotonic()-t,'solver':engine.frame_stats(),'zmin':float(x[:,2].min()),'zmax':float(x[:,2].max()),'table_near_vertices':int((x[:,2]<=.0006).sum())}
 with (out/'frames.jsonl').open('a') as file:file.write(json.dumps(row)+'\n')
 if f%10==0 or f==frames:np.savez(out/'trajectory.npz',cloth=xs,faces=F,dt=dt);print('FRAME',f,row,flush=True)
(out/'complete.json').write_text(json.dumps({'frames':frames,'physical_acceptance':False}))
