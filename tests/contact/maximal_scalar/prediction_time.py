"""Time only the frame-1135 prediction DAT from bitwise identical native trials."""
import argparse
import gc
import json
from pathlib import Path
from cuda.bindings import runtime as cu
import numpy as np
from run import ROOT,fr,Scalar,SharedSimplex
from check_maximal_scalar_dat import FR,read
from vertex_lab.model.data import TransitionPhase


def checked(result):
    if int(result[0]): raise RuntimeError(result)
    return result[1] if len(result)>1 else None


def sample(scalar):
    model,_,_,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
    old=ROOT/'build/checks/franka-adaptive951/adaptive.so'
    s=sim.solvers[0]
    j=s.joint_acceptance
    baseline=SharedSimplex(j,old)
    j.solve=baseline.solve
    ctrl.targets.copy_(read(ROOT/'build/checks/fixed-outer-replay-20261120/fold-simplex-1/motion.npz')['joint_targets'].astype(np.float32))
    run=sim.capture_run(controller=ctrl)
    run.launch(1134)
    assert run.result()['error']==0
    if scalar:
        candidate=Scalar(j,model,ROOT/'build/checks/maximal-scalar-native/libmaximal_scalar_dat.so')
        candidate.solver=SharedSimplex(j,old)
    original=read(FR/'pairs-1135.npz')
    result={}
    class Complete(Exception):pass
    def acceptance(reset):
        assert reset
        for name,buf in [('anchor',j.rigid.anchor),('trial',j.rigid.trial)]:
            np.testing.assert_array_equal(buf.numpy()[0],original[name])
        assert j.has_coverage and not s.point_calls
        def prepare():
            for op in s.states[TransitionPhase.ANCHOR_BIND]:op()
            j.call_path()
            j.coverage_kernel()
        def search():s.dat.advance(True)
        def finish():
            j.rows_kernel()
            j.solve()
            for op in s.states[TransitionPhase.ANCHOR_ACCEPT]:op()
            j.call_publish()
            for op in s.body_transition.anchor_calls:op()
            for op in s.states[TransitionPhase.ANCHOR_BIND]:op()
        graphs=[]
        for fun in (prepare,search,finish):
            graph=fr.gpu.Graph()
            with graph.capture():fun()
            graphs.append(graph)
        stream=fr.gpu.current_stream().cuda_stream
        events=[checked(cu.cudaEventCreate()) for _ in range(4)]
        for graph,event in zip(graphs,events):
            checked(cu.cudaEventRecord(event,stream))
            graph.replay()
        checked(cu.cudaEventRecord(events[-1],stream))
        checked(cu.cudaEventSynchronize(events[-1]))
        result.update(ms=[float(checked(cu.cudaEventElapsedTime(a,b))) for a,b in zip(events,events[1:])],
                      cached=int(s.dat.search_data.control[0,1].item()),mixed=int(j.Rows.item()),
                      status=j.integration.status.numpy()[0].tolist())
        for e in events:checked(cu.cudaEventDestroy(e))
        assert result['status'][2]==0
        raise Complete
    s.accept=acceptance
    try:run._frame()
    except Complete:pass
    assert result
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,required=True)
    out=cli.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for flag in (False,True,True,False):
        results.append(dict(scalar=flag,**sample(flag)))
        (out/'times.json').write_text(json.dumps(results,indent=2))
        gc.collect()
