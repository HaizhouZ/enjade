"""Render native affine surfaces directly (MuJoCo is used only for rendering)."""
import argparse
import json
import subprocess
from pathlib import Path
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output
force_path=out/'force-summary.json'
force={r['frame']:r for r in json.loads(force_path.read_text())} if force_path.exists() else {}
tr=np.load(out/'trajectory.npz')
if 'cloth' in tr:
    config=json.loads((out/'manifest.json').read_text())
    start=config.get('start_frame',0)
    title='Native libuipc '+config['config']['contact']['constitution'].upper()+' + joints'
    cloth,T,faces=tr['cloth'],tr['transforms'],tr['faces']
    m0=np.load('outputs/paper-baselines-X8xT7m/timed-default/model.npz')
else:
    start=0
    m0=np.load(out/'model.npz')
    faces=m0['tri_indices']
    cloth=tr['q'][:,:int(faces.max())+1]
    poses=tr['pose']
    T=np.zeros((*poses.shape[:2],4,4))
    T[:,:,:3,:3]=poses[:,:,3:].reshape(*poses.shape[:2],3,3).transpose(0,1,3,2)
    T[:,:,:3,3]=poses[:,:,:3]
    run=json.loads((out/'run.json').read_text())
    if run['dat_solver'].startswith('maximal joint Jacobi + point DAT'):
        solver = 'Hybrid DAT'
    elif run['dat_solver'] == 'global CCD (libuipc ACCD)':
        solver = 'libuipc ACCD'
    else:
        raise ValueError(run['dat_solver'])
    title=f"EnJade + {solver} | {run['outer']} x {run['inner']}"
meta=json.loads(str(m0['metadata']))
def fmt(x):return ' '.join(map(str,np.asarray(x).ravel()))
local=[np.asarray(b['points']) for b in meta['bodies']]
initial=[cloth[0]]+[v@t[:3,:3].T+t[:3,3] for v,t in zip(local,T[0])]
fs=[faces]+[b['triangles'] for b in meta['bodies']]
colors=['.06 .40 .72 1']+['.52 .58 .64 1']*8+['.12 .43 .85 1','.95 .60 .12 1']
flex=''.join(f'<flexcomp name="s{i}" type="direct" dim="2" point="{fmt(v)}" element="{fmt(f)}" radius=".00008" rgba="{c}"/>' for i,(v,f,c) in enumerate(zip(initial,fs,colors)))
xml=f'<mujoco><visual><global offwidth="960" offheight="600"/><map znear=".003"/><headlight ambient=".4 .4 .4"/></visual><worldbody><light pos="0 -.2 1.5" dir="0 0 -1" directional="true"/><geom type="plane" size="2 2 .02" rgba=".89 .89 .89 1"/>{flex}</worldbody></mujoco>'
m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);rend=mj.Renderer(m,600,960)
cam=mj.MjvCamera();cam.lookat[:]=[.36,0,.085];cam.distance=.78;cam.azimuth=153;cam.elevation=-22
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','960x600','-framerate','30','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out/'first-grasp.mp4')],stdin=subprocess.PIPE)
for k in range(0,len(T),4):
    current=[cloth[k]]+[v@t[:3,:3].T+t[:3,3] for v,t in zip(local,T[k])]
    d.qpos[:]=np.concatenate([v-v0 for v,v0 in zip(current,initial)]).ravel()
    mj.mj_kinematics(m,d);mj.mj_flex(m,d);mj.mj_camlight(m,d)
    rend.update_scene(d,camera=cam);rend.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE]=False
    im=Image.fromarray(rend.render())
    close=mj.MjvCamera();close.lookat[:]=T[k,8:10,:3,3].mean(axis=0)+[0,0,-.035];close.distance=.155;close.azimuth=155;close.elevation=-11
    rend.update_scene(d,camera=close);rend.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE]=False
    im.paste(Image.fromarray(rend.render()).resize((335,210)),(624,389))
    draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,37),fill=(27,35,43));draw.text((10,6),f'{title} | Frame {k+start} | {(k+start)/120:.2f} s',font=font,fill='white')
    if k+start in force:
        row=force[k+start]
        draw.rectangle((0,38,960,66),fill=(27,35,43))
        draw.text((10,40),f"Cloth |Fn|: L {np.linalg.norm(row['left_cloth_N']):.1f} / R {np.linalg.norm(row['right_cloth_N']):.1f} N | Left ground Nz: {row['left_ground_N'][2]:.1f} N",font=font,fill='white')
    proc.stdin.write(im.tobytes())
    if k==0 or k+start in (96,144,180,240,300,360,420,480,540):im.save(out/f'frame-{k+start}.png')
proc.stdin.close();assert proc.wait()==0;rend.close()
