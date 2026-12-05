"""Sum native exported contact gradients by physical body and interaction type."""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('output',type=Path);out=p.parse_args().output
offsets=json.loads((out/'vertex-offsets.json').read_text())
manifest=json.loads((out/'manifest.json').read_text());dt=manifest['dt']
rows=[]
for f in sorted(out.glob('contact-*.npz'),key=lambda p:int(p.stem.split('-')[1])):
    data=np.load(f);row={'frame':int(f.stem.split('-')[1])}
    for body,label in [(8,'left'),(9,'right'),(10,'cloth')]:
        end=offsets[body+1] if body<10 else offsets[body]+1681
        for interaction,types in [('cloth',['PT','EE','PE','PP','SIMPLEX']),('ground',['PH']),('finger',['SIMPLEX'])]:
            for kind in ['N','F']:
                force=np.zeros(3);count=0
                for typ in types:
                    key=typ+'+'+kind
                    if key+'_i' not in data:continue
                    idx=data[key+'_i'].ravel();grad=data[key+'_grad'].reshape(-1,3)
                    mask=(idx>=offsets[body])&(idx<end)
                    if typ == 'SIMPLEX':
                        if len(idx)%4:
                            raise ValueError('Expected four vertex gradients per simplex contact')
                        has_cloth=(idx.reshape(-1,4)>=offsets[10]).any(axis=1).repeat(4)
                        mask &= (~has_cloth if interaction=='finger' else has_cloth)
                    force-=grad[mask].sum(axis=0)/dt**2
                    count+=int(np.count_nonzero(np.linalg.norm(grad[mask],axis=1)>1e-15))
                row[f'{label}_{interaction}_{kind}']=force.tolist()
                row[f'{label}_{interaction}_{kind}_entries']=count
    rows.append(row)
(out/'force-summary.json').write_text(json.dumps(rows,indent=2))
for a,b in [(80,96),(97,120),(121,144),(145,180)]:
    sub=[r for r in rows if a<=r['frame']<=b]
    if not sub:continue
    print(a,b)
    for name in ['left_cloth_N','right_cloth_N','left_ground_N','right_ground_N']:
        z=np.array([r[name][2] for r in sub]);print(name,'vertical min mean max',z.min(),z.mean(),z.max(),'positive frames',int(np.count_nonzero(z>.1)))
for r in rows:
    if r['frame'] in [96,120,144,180]:
        print('FRAME',r['frame'],{k:np.round(v,3).tolist() for k,v in r.items() if not k.endswith('entries') and k!='frame'})
