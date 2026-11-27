"""First-fold causal controls. Relaxed rows are diagnostic only."""
import argparse
import json
from pathlib import Path

import numpy as np
from run import ROOT,HERE,Scalar,fr,ExperimentRecord


class Diagnostic(Scalar):
    def solve(self):
        stream=int(fr.gpu.current_stream().cuda_stream)
        saved=self.saved
        if self.relax:
            saved.copy_(self.j.Rows)
        if self.lib.append_scalar(self.data,stream):
            raise RuntimeError('assembling diagnostic joint rows failed')
        if self.unit:
            self.caps_cost[self.j.soft_count:].fill_(1.)
        if self.relax:
            self.j.Rows.copy_(saved)
        self.solver.solve()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,required=True)
    out=cli.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    lib=ROOT/'build/checks/maximal-scalar-native/libmaximal_scalar_dat.so'
    report={}
    with ExperimentRecord(out,[__file__,HERE/'run.py',HERE/'acceptance.cu',lib,
                               fr.SOURCE/'model.npz',fr.SOURCE/'motion.npz']) as record:
        for unit,relax in ((False,False),(True,False),(False,True),(True,True)):
            m,meta,_,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
            j=sim.solvers[0].joint_acceptance
            exp=Diagnostic(j,m,lib)
            exp.unit,exp.relax,exp.saved=unit,relax,fr.gpu.zeros_like(j.Rows)
            name=f'unit{int(unit)}-relax{int(relax)}'
            record.case(name,sim,fr.SOURCE/'model.npz')
            run=sim.capture_run(controller=ctrl,record=420)
            run.launch(420)
            status=run.result()
            result=dict(status=status)
            if not status['error']:
                rec=run.records[0]
                pose=rec.poses[180:421].numpy()[:,7]
                rest=m.rest[:m.soft_vertex_count]
                ids=np.flatnonzero((abs(rest[:,0]-.22)<.016)&(abs(rest[:,1]+.17525)<.02))
                center=rec.positions[180:421].numpy()[:,ids].mean(1)
                rel=np.linalg.solve(pose[:,3:].reshape(-1,3,3).transpose(0,2,1),
                                    (center-pose[:,:3])[...,None])[...,0]
                result.update(drift_mm=float(1000*np.linalg.norm(rel-rel[0],axis=1).max()),
                              patch_travel_mm=float(1000*np.linalg.norm(center[-1]-center[0])))
            report[name]=result
            (out/'result.json').write_text(json.dumps(report,indent=2))
            del run,exp,j,sim,ctrl
            import gc
            gc.collect()


if __name__=='__main__':
    main()
