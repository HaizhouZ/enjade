"""Endpoint surface crossing audit; not a continuous-path certificate."""
import argparse
import json
from pathlib import Path
import numpy as np
def intersect(a,b,tol):
    # Segment-triangle intersections strictly inside both segment and face.
    hits=np.zeros((len(a),len(b)),bool)
    A,B,C=b.transpose(1,0,2)
    e1=B-A; e2=C-A
    for j in range(3):
        s=a[:,j,None,:]; v=a[:,(j+1)%3,None,:]-s
        h=np.cross(v,e2); det=(e1*h).sum(-1)
        inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-14)
        d=s-A; u=(d*h).sum(-1)*inv; h2=np.cross(d,e1)
        w=(v*h2).sum(-1)*inv; t=(e2*h2).sum(-1)*inv
        hits |= (u>tol)&(w>tol)&(u+w<1-tol)&(t>tol)&(t<1-tol)&(inv!=0)
    return hits
a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]); b=np.array([[[.2,.2,-1],[.2,.2,1],[.8,.8,1]]])
assert intersect(b,a,1e-8).all() and not intersect(a,a+[0,0,1],1e-8).any()

p=argparse.ArgumentParser();p.add_argument('output',type=Path);out=p.parse_args().output
tr=np.load(out/'trajectory.npz');meta=json.loads(str(np.load('outputs/paper-baselines-X8xT7m/timed-default/model.npz')['metadata']))
F=tr['faces'];results={}
for i in [8,9]:
    body=meta['bodies'][i];local=np.asarray(body['points']);faces=np.asarray(body['triangles']);counts=[]
    for q,Ts in zip(tr['cloth'],tr['transforms']):
        T=Ts[i];a=(local@T[:3,:3].T+T[:3,3])[faces];b=q[F]
        keep=((b.max(1)>=a.min((0,1)))&(b.min(1)<=a.max((0,1)))).all(1);b=b[keep]
        counts.append(int((intersect(a,b,1e-8)|intersect(b,a,1e-8).T).sum()))
    bad=np.flatnonzero(counts)
    results[body['name']]={'frames':len(bad),'first':int(bad[0]) if len(bad) else None,'max_pairs':max(counts),'per_frame':counts}
counts=[]
for Ts in tr['transforms']:
    pair=[]
    for i in (8,9):
        body=meta['bodies'][i];T=Ts[i]
        pair.append((np.asarray(body['points'])@T[:3,:3].T+T[:3,3])[np.asarray(body['triangles'])])
    a,b=pair;counts.append(int((intersect(a,b,1e-8)|intersect(b,a,1e-8).T).sum()))
bad=np.flatnonzero(counts)
results['left_right_finger']={'frames':len(bad),'first':int(bad[0]) if len(bad) else None,'max_pairs':max(counts),'per_frame':counts}
(out/'surface-crossings.json').write_text(json.dumps(results,indent=2))
for name,r in results.items():print(name,r['frames'],r['first'],r['max_pairs'])
