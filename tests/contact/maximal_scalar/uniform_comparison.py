"""Uniform objective on the same optimized Franka simplex used by the reference."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
from run import ROOT,HERE,fr,Scalar,SharedSimplex,ExperimentRecord
import check_maximal_scalar_dat as oracle


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--g1',action='store_true')
    parser.add_argument('--endpoint',action='store_true')
    parser.add_argument('--historical-floor',action='store_true')
    parser.add_argument('--box-search', action='store_true', help='Use the same BVH bound as spatial Franka while retaining the scalar LP')
    args=parser.parse_args()
    if args.box_search and args.g1:
        parser.error("--box-search is a Franka search comparison")
    if args.historical_floor and not (args.g1 and args.endpoint):
        parser.error('--historical-floor requires --g1 and --endpoint')
    out=args.output
    if args.g1 and not args.endpoint:
        from shared_scenes import run_scene
        run_scene('g1',out)
        return
    out.mkdir(parents=True,exist_ok=False)
    if args.g1:
        model=json.loads(str(oracle.read(oracle.G1/'g1-old-joint-penetration-619b-check/model.npz')['metadata']))
        native=oracle.solve
        def uniform(A,b,caps,w,method='highs-ds'):
            return native(A,b,caps,np.ones_like(w),method)
        oracle.solve=uniform
        try:
            oracle.g1_live(out,model,args.endpoint,args.historical_floor)
        finally:
            oracle.solve=native
        return
    directory = 'maximal-scalar-endpoint-native' if args.endpoint else 'maximal-scalar-native'
    lib=ROOT/'build/checks'/directory/'libmaximal_scalar_dat.so'
    backend=ROOT/'build/checks/franka-adaptive951/adaptive.so'
    sources = [__file__, HERE/'run.py', HERE/'acceptance.cu', lib, backend,
               fr.SOURCE/'model.npz', fr.SOURCE/'motion.npz']
    search = nullcontext()
    if args.box_search:
        from point_support import search_kernels
        from shared_scenes import OWNER_BACKEND
        search = search_kernels(OWNER_BACKEND.parent, 'body_box_support')
        sources.extend([HERE/'point_support.py', OWNER_BACKEND.with_name('body_box_support.so')])
    with ExperimentRecord(out,sources) as record:
        with search:
            m,meta,reference,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
        j=sim.solvers[0].joint_acceptance
        exp=Scalar(j,m,lib, historical_endpoint=args.endpoint)
        exp.solver=SharedSimplex(j,backend)
        m.save(out/'model.npz')
        meta.update(coordinate_box_search=args.box_search,endpoint_bound=args.endpoint,dat_solver='maximal_scalar_uniform_adaptive',position_tolerance_m=.0001,axis_tolerance=.01)
        record.case('franka-uniform-matched-backend',sim,out/'model.npz')
        try:
            fr.run_replanned(out,m,meta,reference,sim,ctrl,0.,True)
        finally:
            (out/'simplex.json').write_text(json.dumps(exp.solver.stats.numpy().tolist()))


if __name__=='__main__':
    main()
