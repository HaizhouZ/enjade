"""User-authorized direct reference execution, with FP32 inverse adaptation."""
import argparse
import gc
import json
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[2]
REFERENCE=Path('/home/harper/Documents/vertex_lab_archive/20261103-contact-cleanup/reference-linear-delassus')
os.environ['VERTEX_NATIVE_DIR']=str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY']=str(ROOT/'build/native/artifacts')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
from scipy.linalg.lapack import sgetrf,sgetri
from vertex_lab.solver import runtime
from evidence import ExperimentRecord,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Fresh contact-checks output required')
    out.mkdir();stage=out/'reference';stage.mkdir()
    originals=[]
    for name in ('native_stiffness.py','run.py'):
        source=REFERENCE/(name+'.txt');target=stage/name
        target.write_bytes(source.read_bytes())
        if digest(source)!=digest(target):raise RuntimeError('Reference copy changed')
        originals.extend((source,target))
    original_simulation=runtime.Simulation;original_inverse=np.linalg.inv
    original_argv=sys.argv.copy();expected=None;baseline=None;summaries=[]
    with ExperimentRecord(out,originals) as record:
        record.data.update(intervention='Direct original-file normal/al/linear/native run; only np.linalg.inv adapted to explicit FP32',
            user_authorized_archived_entry=True,initialization='current sole inertial target',commands=[],models={})
        record.write()
        for tag,mode in [('baseline','baseline'),('shadow','shadow'),('normal','normal'),('normal-repeat','normal')]:
            inversion_count=0
            def inverse_fp32(matrix):
                nonlocal inversion_count
                if matrix.dtype!=np.float32 or matrix.shape not in ((3,3),(6,6)):
                    raise RuntimeError('Unexpected reference runtime inverse')
                lu,piv,info=sgetrf(np.array(matrix,dtype=np.float32,order='F',copy=True),overwrite_a=True)
                if info:raise RuntimeError(f'FP32 factorization failed: {info}')
                value,info=sgetri(lu,piv,overwrite_lu=True)
                if info or value.dtype!=np.float32 or not np.isfinite(value).all():
                    raise RuntimeError(f'FP32 inversion failed: {info}')
                inversion_count+=1
                return value
            def observe_simulation(models,*positional,**keywords):
                nonlocal expected
                path=out/(tag+'-model.npz');models[0].save(path)
                model_path=out/'baseline-model.npz'
                if tag!='baseline':
                    with np.load(model_path) as a,np.load(path) as b:
                        if set(a.files)!=set(b.files) or any(a[k].tobytes()!=b[k].tobytes() for k in a.files):
                            raise RuntimeError('Original builder produced different models')
                simulation=original_simulation(models,*positional,**keywords)
                condition=record.case(tag,simulation,model_path,expected=expected)
                if expected is None:expected=condition
                record.data['models'][tag]=dict(path=str(path),sha256=digest(path));record.write()
                np.linalg.inv=inverse_fp32
                return simulation
            runtime.Simulation=observe_simulation
            sys.argv=[str(stage/'native_stiffness.py'),mode,'--tag',str(out/tag),
                      '--frames','200','--tangent','al','--update','linear','--bookkeeping','native']
            record.data['commands'].append(sys.argv.copy());record.write()
            print('START',tag,flush=True)
            try:
                namespace=runpy.run_path(str(stage/'native_stiffness.py'),run_name='__main__')
                soft=namespace['model'].soft_vertex_count
                if mode=='normal' and inversion_count!=123000:
                    raise RuntimeError(f'Unexpected inverse count: {inversion_count}')
                del namespace
            finally:
                runtime.Simulation=original_simulation;np.linalg.inv=original_inverse;sys.argv=original_argv
            with np.load(out/(tag+'.npz')) as saved:
                trajectory={k:saved[k].copy() for k in ('q','trial','anchor')}
            q=trajectory['q']
            if q.shape[0]!=201 or q.dtype!=np.float32 or not np.isfinite(q).all():
                raise RuntimeError('Invalid original-file trajectory')
            if tag=='baseline':baseline=trajectory
            if tag=='shadow' and any(not np.array_equal(trajectory[k],baseline[k]) for k in trajectory):
                raise RuntimeError('Original shadow differs from original baseline')
            z=q[:,:soft,2].astype(float);z-=z.mean(axis=1,keepdims=True)
            summaries.append(dict(tag=tag,late_range_mm=float(np.ptp(z[-50:],axis=0).max()*1000),
                late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(z[-50:],n=2,axis=0)**2))*1000),
                fp32_inverse_calls=inversion_count,accepted=False))
            (out/'metrics.json').write_text(json.dumps(summaries,indent=2))
            print('RESULT',json.dumps(summaries[-1]),flush=True)
            gc.collect()


if __name__=='__main__':main()
