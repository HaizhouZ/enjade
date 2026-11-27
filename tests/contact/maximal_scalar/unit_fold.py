"""Full Franka transfer with uniform weights, retaining the same joint error box."""
import argparse
import json
from pathlib import Path

from ablation import Diagnostic
from run import ROOT,HERE,fr,ExperimentRecord


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    lib=ROOT/'build/checks/maximal-scalar-native/libmaximal_scalar_dat.so'
    with ExperimentRecord(out,[__file__,HERE/'run.py',HERE/'ablation.py',HERE/'acceptance.cu',
            HERE/'../franka_shared_simplex.cu',lib,fr.SOURCE/'model.npz',fr.SOURCE/'motion.npz']) as record:
        m,meta,reference,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
        j=sim.solvers[0].joint_acceptance
        solver=Diagnostic(j,m,lib)
        solver.unit,solver.relax,solver.saved=True,False,None
        m.save(out/'model.npz')
        meta.update(dat_solver='maximal_scalar_uniform',position_tolerance_m=.0001,axis_tolerance=.01)
        record.case('franka-scalar-uniform',sim,out/'model.npz')
        try:
            fr.run_replanned(out,m,meta,reference,sim,ctrl,0.,True)
        finally:
            (out/'simplex.json').write_text(json.dumps(solver.solver.stats.numpy().tolist()))


if __name__=='__main__':
    main()
