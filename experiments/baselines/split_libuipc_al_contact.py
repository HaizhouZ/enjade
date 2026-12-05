"""Label raw AL gradient entries using that frame's final assembly extents.

No contact force is recomputed. Refuse unrecognized reporters or size mismatch.
The native receiver's stable selection preserves assembly order over all vertices.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('output',type=Path)
p.add_argument('console',type=Path)
a=p.parse_args()
start=json.loads((a.output/'manifest.json').read_text()).get('start_frame',0)
labels={'ALSimplexFrictionalContact':'SIMPLEX+F','ALSimplexNormalContact':'SIMPLEX+N',
        'ALVertexHalfPlaneFrictionalContact':'PH+F','ALVertexHalfPlaneNormalContact':'PH+N'}
# SIMPLEX groups both native PT and EE, preserving their individual entries.
frames={}; current=None; extents={}
for line in a.console.read_text().splitlines():
    m=re.search(r'>>> Begin Frame: (\d+)',line)
    if m: current=int(m[1])+start; extents={}
    m=re.search(r'<uipc::backend::cuda::(\w+)> DyTopo Grad3 count: (\d+)',line)
    if m:
        if m[1] not in labels: raise RuntimeError(f'Unexpected reporter: {m[1]}')
        extents[m[1]]=int(m[2])
    if '<<< End Frame:' in line: frames[current]=list(extents.items())
summary=[]
for f in sorted(a.output.glob('contact-*.npz')):
    frame=int(f.stem.split('-')[1]); raw=dict(np.load(f))
    if 'AL+RAW_i' not in raw: continue
    idx=raw['AL+RAW_i']; grad=raw['AL+RAW_grad']
    raw={k:v for k,v in raw.items() if k.startswith('AL+RAW')}
    sizes=frames[frame]
    assert sum(n for _,n in sizes)==len(idx),(frame,sizes,len(idx))
    start=0
    for reporter,n in sizes:
        key=labels[reporter]
        raw[key+'_i']=idx[start:start+n]
        raw[key+'_grad']=grad[start:start+n]
        start+=n
    np.savez(f,**raw)
    summary.append({'frame':frame,'extents':sizes,'total':len(idx)})
(a.output/'al-export-extents.json').write_text(json.dumps({'note':'SIMPLEX pools native PT and EE; values are final assembled gradients, not post-acceptance forces.','frames':summary},indent=2))
