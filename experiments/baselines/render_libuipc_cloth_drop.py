"""MuJoCo renders saved cloth geometry only; no simulation or interpolation."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('output',type=Path);out=p.parse_args().output;man=json.loads((out/'manifest.json').read_text());z=np.load(out/'trajectory.npz');X=z['cloth'];F=z['faces'];dt=float(z['dt'])
def fmt(x):return ' '.join(map(str,np.asarray(x).ravel()))
xml=f'<mujoco><visual><global offwidth="960" offheight="720"/><map znear=".001"/><headlight ambient=".4 .4 .4"/></visual><worldbody><light pos="0 0 1" dir="0 0 -1" directional="true"/><geom type="plane" size="1 1 .02" rgba=".94 .94 .94 1"/><flexcomp name="cloth" type="direct" dim="2" point="{fmt(X[0])}" element="{fmt(F)}" radius=".0001" rgba=".12 .47 .71 1"/></worldbody></mujoco>'
m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);r=mj.Renderer(m,720,960);cam=mj.MjvCamera();cam.lookat[:]=[0,0,.09];cam.distance=.85;cam.azimuth=125;cam.elevation=-25;font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);stats={v['frame']:v['solver'] for v in map(json.loads,(out/'frames.jsonl').read_text().splitlines())}
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','960x720','-framerate','30','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out/'drop.mp4')],stdin=subprocess.PIPE)
for k,x in enumerate(X):
 d.qpos[:]=(x-X[0]).ravel();mj.mj_kinematics(m,d);mj.mj_flex(m,d);mj.mj_camlight(m,d);r.update_scene(d,camera=cam);r.scene.flags[mj.mjtRndFlag.mjRND_CULL_FACE]=False;im=Image.fromarray(r.render());dr=ImageDraw.Draw(im);dr.rectangle((0,0,960,62),fill=(27,35,43));dr.text((10,4),f'Native AL-IPC | Tilt 45 deg | Initial downward speed {man["initial_downward_speed"]} m/s',font=font,fill='white');dr.text((10,32),f'Frame {k} | {k*dt:.3f} s'+(f' | Outer {stats[k]["newton_iterations"]} | PCG {stats[k]["linear_solver_iterations"]}' if k else ''),font=font,fill='white');proc.stdin.write(im.tobytes())
 if k in [0,5,10,20,40,80,180]:im.save(out/f'frame-{k}.png')
proc.stdin.close();assert proc.wait()==0;r.close()
