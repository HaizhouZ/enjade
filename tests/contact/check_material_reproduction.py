"""Compare loaded/current-source material kernels without altering native state."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

from run_diagonal_planes import ROOT,np,Model,Simulation,SolverSettings
from evidence import ExperimentRecord,digest

NAME='assembly_bsr_runtime_material_program_d10c9098b77b'
BUFFERS=('coefficients','inverse','rhs','active','diagnostic')


class Shadow:
    def __init__(self,solver,module,output):
        from vertex_lab.aot.dispatch import programs
        self.s=solver;self.output=output;self.records=[];self.outer=0
        self.original=solver.assembly.call_material
        group=replace(programs().assembly.bsr.runtime,_material_0=module['material'])
        self.shadow=group.bind_kernel_material(solver.assembly,False,6,False)
        solver.assembly.call_material=self.call

    def capture(self):
        return {name:getattr(self.s.assembly.data,name).numpy().copy() for name in BUFFERS}

    def restore(self,values):
        for name,value in values.items():getattr(self.s.assembly.data,name).copy_(value)

    def call(self):
        self.outer+=1;before=self.capture();self.original();native=self.capture()
        try:
            self.restore(before);self.shadow();shadow=self.capture()
            differences={}
            for name in BUFFERS:
                a=native[name];b=shadow[name]
                if name=='active':
                    count=int(a[0]);other=int(b[0])
                    equal=count==other and np.array_equal(np.sort(a[1:count+1]),np.sort(b[1:other+1]))
                    differences[name]=dict(equal=bool(equal),native_count=count,shadow_count=other)
                else:
                    equal=a.tobytes()==b.tobytes()
                    differences[name]=dict(equal=equal,max_absolute=float(np.max(abs(a-b),initial=0)))
            if not all(x['equal'] for x in differences.values()) and not (self.output/'first-difference.npz').exists():
                inputs=dict(factors=self.s.assembly.data.factors.numpy(),forces=self.s.assembly.data.forces.numpy(),
                            trial=self.s.integration.trial.numpy(),anchor=self.s.integration.anchor.numpy())
                np.savez_compressed(self.output/'first-difference.npz',**inputs,
                    **{f'{stage}_{key}':value for stage,values in [('before',before),('native',native),('shadow',shadow)] for key,value in values.items()})
            self.records.append(dict(outer=self.outer,differences=differences))
        finally:
            self.restore(native)
            if any(value.tobytes()!=getattr(self.s.assembly.data,name).numpy().tobytes() for name,value in native.items()):
                raise RuntimeError('Native output restoration failed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):p.error('Fresh output required')
    out.mkdir();artifacts=ROOT/'build/native/artifacts';manifest=artifacts/'manifest.json';manifest_hash=digest(manifest)
    original=json.loads(manifest.read_text())
    code='''from vertex_lab.aot import build
from pathlib import Path
import json,sys
name,folder,target=sys.argv[1:];folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
build.initialize_worker(False)
fingerprint=build.compile_entry(name,folder,manifest['architecture'],None,False,True)
destination=folder/(name+'-'+fingerprint[:16]+'.so')
if destination.exists():raise FileExistsError(destination)
entry=build.compile_entry(name,folder,manifest['architecture'],None,False)
if entry['arguments']!=manifest['kernels'][name]['arguments']:raise RuntimeError('Typed operands differ')
Path(target).write_text(json.dumps(entry,indent=2))
'''
    with (out/'compile.log').open('w') as log:
        subprocess.run([sys.executable,'-c',code,NAME,str(artifacts),str(out/'compiled.json')],
                       env=os.environ|{'PYTHONPATH':str(ROOT/'src')},stdout=log,stderr=subprocess.STDOUT,check=True)
    if digest(manifest)!=manifest_hash:raise RuntimeError('Manifest changed')
    entry=json.loads((out/'compiled.json').read_text());binary=artifacts/entry['file']
    from vertex_lab.aot.dispatch import runtime_library
    runtime_library()
    import tvm_ffi
    module=tvm_ffi.load_module(binary)
    fixture=Path(__file__).with_name('fixtures')/'flat-diagonal.npz';baseline=None;expected=None;summaries=[]
    with ExperimentRecord(out,[fixture,binary,out/'compiled.json']) as record:
        record.data['intervention']='Read-only current-source material shadow; all native outputs restored before PCG'
        record.data['shadow_kernel']=entry;record.write()
        for arm in ['native','shadow']:
            model=Model.load(fixture);sim=Simulation([model],dt=.01,sweeps=5,substeps=1,gravity=(0,0,-9.81),cache_capacity=262144,
                solver_options=SolverSettings(inner=10,residual_forwarding=True,linesearch=False,dat_max_passes=2,
                    affine_bodies=False,joint_dat=False,coupled_contact=False))
            sim.graph=None;s=sim.solvers[0]
            conditions=record.case(arm,sim,fixture,expected=expected)
            if expected is None:expected=conditions
            hook=Shadow(s,module,out) if arm=='shadow' else None
            trajectory=[sim.worlds[0].positions().copy()]
            try:
                for frame in range(1,201):
                    sim.step();trajectory.append(sim.worlds[0].positions().copy())
                    if frame%50==0:print(arm,frame,flush=True)
            finally:
                np.savez_compressed(out/(arm+'.npz'),q=np.asarray(trajectory))
                if hook:(out/'comparisons.json').write_text(json.dumps(hook.records,indent=2))
            if arm=='native':baseline=np.asarray(trajectory)
            elif not np.array_equal(baseline,np.asarray(trajectory)):raise RuntimeError('Shadow observer changed native trajectory')
            summaries.append(dict(arm=arm,frames=200,bitwise_native=True,
                differing_outers=sum(not all(d['equal'] for d in r['differences'].values()) for r in hook.records) if hook else 0))
        if digest(manifest)!=manifest_hash:raise RuntimeError('Manifest changed')
        (out/'summary.json').write_text(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
