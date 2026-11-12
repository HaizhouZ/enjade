"""Installed native work/reduction kernels against independent scalar contact work."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from types import SimpleNamespace as NS
import numpy as np
from scipy.integrate import quad
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.solver.dual_state_step import GAUSS
from check_normal_complementarity import reference


def check():
    tensor=lambda x,dtype='float32':gpu.tensor(np.asarray(x,dtype=dtype))
    header=np.zeros((1,65),'int32');header[0,Field.collision_thickness]=3
    owner=NS(
        integration=NS(trial=tensor([[[-.0,0,-.0002]]]),integers=tensor(header,'int32'),scalars=gpu.zeros((1,4)),status=tensor([[0,1,0]],'int32')),
        assembly=NS(rhs=gpu.zeros(3),residual=gpu.zeros((1,3,1))),
        direction=tensor([[0,0,.0003]]),
        plane=NS(tangent_compliance=gpu.zeros((1,1,2,1)),state=gpu.zeros((1,1,4,1)),active=gpu.zeros((1,1,1),dtype='int32'),depth=gpu.zeros((1,1,1)),compliance=gpu.zeros((1,1,1)),table=gpu.zeros((1,1,22))),
        history=NS(data=gpu.zeros((1,16,1)),state=gpu.zeros((1,1,8)),rows=gpu.zeros((1,1),dtype='int32')),
        inputs=gpu.zeros((1,1,20)),contact_compliance=tensor([[.001]]),contact_tangent_compliance=tensor([[[.001,.001]]]),contact_area_weight=tensor([[1.]]),quadrature=tensor(GAUSS),old_q_offset=0,
        work=gpu.empty((130,19),dtype='float64'),stats=gpu.zeros((1,8),dtype='float64'))
    data=np.zeros((1,16,1),'float32');data[0,12,0]=0
    owner.history.data.copy_(data)
    state=np.zeros((1,1,8),'float32');state[0,0,[2,3,6,7]]=[10,1000,1,1];owner.history.state.copy_(state)
    terms=programs().solver.soft_linesearch.bind_kernel_terms(owner,False,6,False,False)
    finish=programs().solver.soft_linesearch.bind_kernel_finish(owner,False,6,False)
    for form in (0,1,2):
        header[0,Field.contact_normal_form]=form;owner.integration.integers.copy_(header)
        row=reference(np.array([[-.0002,10,.001]]),form==2)[0] if form else [10.2,1000]
        f,k=max(row[0],0),row[1]
        inputs=np.zeros((1,1,20),'float32');inputs[0,0,:4]=np.array([0,-1,-1,-1],'int32').view('float32')
        inputs[0,0,4]=1;inputs[0,0,10]=f;inputs[0,0,16]=k
        owner.inputs.copy_(inputs);owner.assembly.rhs.copy_(np.array([0,0,f],'float32'))
        owner.assembly.residual.copy_(np.array([[[0],[0],[f-k*.0003]]],'float32'))
        owner.direction.copy_(np.array([[0,0,.0003]],'float32'))
        terms();values=owner.work.numpy().sum(axis=0)
        # Use actual float32 inputs for the independent integral.
        x=float(owner.integration.trial.numpy()[0,0,2]);d=float(owner.direction.numpy()[0,2])
        expected=[]
        for choice in range(9):
            amount=2.**-choice
            def work(t):
                gap=x+d*t
                fn=max(10-1000*gap,0) if form==0 else max(reference(np.array([[gap,10,float(np.float32(.001))]]),form==2)[0,0],0)
                return -fn*d
            expected.append(quad(work,0,amount,epsabs=1e-12,limit=200)[0])
        # The estimator is not a guaranteed bound; use separate numerical oracle tolerances.
        np.testing.assert_allclose(values[:9],expected,rtol=.01,atol=2e-6)
        assert np.all(values[10:]>=0)
        if form==0:np.testing.assert_array_equal(values[10:],0)
        slope=values[9];best=0.;selected=0.;selected_error=0.
        for choice in range(9):
            amount=2.**-choice;w,e=values[choice],values[10+choice]
            accepted=slope<0 and w+e<=1e-4*amount*slope and e<=.01*max(-w,1e-14)
            if accepted and w<best:best=w;selected=amount;selected_error=e
        finish();stats=owner.stats.numpy()[0]
        np.testing.assert_allclose(stats[:4],[selected,slope,best,selected_error],rtol=2e-6,atol=1e-10)
        np.testing.assert_allclose(owner.direction.numpy()[0,2],d*selected,rtol=1e-7,atol=1e-12)
        print('PASS installed native terms/finish',form,'alpha',selected,'work',best,'error',selected_error,flush=True)

    # A minmap row exactly at (gap,p)=(0,0) has F=0 but K=100/s.
    # The outward segment has no contact work: the assembled quadratic must
    # still be removed, even though its affine force intercept is zero.
    header[0,Field.contact_normal_form]=1;owner.integration.integers.copy_(header)
    owner.integration.trial.zero_()
    state[0,0,2]=0;owner.history.state.copy_(state)
    k=float(reference(np.array([[0.,0.,float(np.float32(.001))]]),False)[0,1])
    inputs[0,0,8:11]=0;inputs[0,0,16]=k;owner.inputs.copy_(inputs)
    d=float(np.float32(.0003))
    owner.direction.copy_(np.array([[0,0,d]],'float32'));owner.assembly.rhs.zero_()
    owner.assembly.residual.copy_(np.array([[[0],[0],[-k*d]]],'float32'))
    terms();values=owner.work.numpy().sum(axis=0)
    np.testing.assert_allclose(values[:9],0,rtol=0,atol=2e-9)
    assert .5*k*d*d > .004, 'Fixture must expose the omitted quadratic subtraction'
    print('PASS zero-force/nonzero-curvature row: all nine outward work candidates zero',flush=True)


if __name__=='__main__':check()
