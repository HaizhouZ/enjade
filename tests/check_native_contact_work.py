"""Installed native work/reduction kernels against independent scalar contact work."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from types import SimpleNamespace as NS
import numpy as np
from scipy.integrate import quad
from cuda.bindings import driver as cuda
from cutlass import cute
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
    native=programs().solver.soft_linesearch
    def terms():
        native.terms(False,6,False,False)(
            None, cute.runtime.from_dlpack(owner.assembly.residual).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.assembly.rhs).mark_layout_dynamic(leading_dim=0),
            None,None,None,None,None,None,
            cute.runtime.from_dlpack(owner.contact_area_weight).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.contact_compliance).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.contact_tangent_compliance).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.direction).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.history.data).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.history.rows).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.history.state).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.inputs).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.integration.integers).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.integration.scalars).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.integration.status).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.integration.trial).mark_layout_dynamic(leading_dim=2),
            None,None,None,None,None,
            cute.runtime.from_dlpack(owner.plane.active).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.plane.compliance).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.plane.depth).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.plane.state).mark_layout_dynamic(leading_dim=3),
            cute.runtime.from_dlpack(owner.plane.table).mark_layout_dynamic(leading_dim=2),
            cute.runtime.from_dlpack(owner.plane.tangent_compliance).mark_layout_dynamic(leading_dim=3),
            cute.runtime.from_dlpack(owner.quadrature).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.work).mark_layout_dynamic(leading_dim=1),
            1.0,cuda.CUstream(gpu.current_stream().cuda_stream))
    def finish():
        native.finish(False,6,False)(None,
            cute.runtime.from_dlpack(owner.direction).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.stats).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(owner.work).mark_layout_dynamic(leading_dim=1),
            1,cuda.CUstream(gpu.current_stream().cuda_stream))
    for form in (1,2):
        header[0,Field.contact_normal_form]=form;owner.integration.integers.copy_(header)
        row=reference(np.array([[-.0002,10,.001]]),form==2)[0]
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
                fn=max(reference(np.array([[gap,10,float(np.float32(.001))]]),form==2)[0,0],0)
                return -fn*d
            expected.append(quad(work,0,amount,epsabs=1e-12,limit=200)[0])
        # The estimator is not a guaranteed bound; use separate numerical oracle tolerances.
        np.testing.assert_allclose(values[:9],expected,rtol=.01,atol=2e-6)
        assert np.all(values[10:]>=0)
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


    # Work contributed by mesh rows starts after one vector and one plane block.
    # Use two distinct rows and permute the slot IDs to catch missed/repeated tails.
    packets = np.repeat(inputs, 2, axis=1)
    packets[0, 1, 10] = 1.0
    row_work = []
    for packet in packets[0]:
        owner.inputs.copy_(packet.reshape(1, 1, 20))
        terms()
        row_work.append(owner.work.numpy()[2:].sum(axis=0))

    capacity = 16385
    slots = np.random.default_rng(43).permutation(capacity).astype(np.int32)
    classes = (np.arange(capacity) % 3 == 0).astype(np.int32)
    owner.history.rows = tensor(slots[None, :], 'int32')
    owner.history.state = tensor(np.repeat(state, capacity, axis=1))
    owner.history.data = tensor(np.repeat(data, capacity, axis=2))
    owner.inputs = tensor(packets[:, classes, :])
    for name in ('contact_area_weight', 'contact_compliance', 'contact_tangent_compliance'):
        original = getattr(owner, name).numpy()
        setattr(owner, name, tensor(np.repeat(original, capacity, axis=1)))
    for n in (0, 15, 17, 2049, 8193, capacity):
        owner.integration.status.copy_(np.array([[0, n, 0]], np.int32))
        terms()
        expected = np.bincount(classes[slots[:n]], minlength=2) @ np.asarray(row_work)
        np.testing.assert_allclose(owner.work.numpy()[2:].sum(axis=0), expected,
                                   rtol=1e-10, atol=1e-12)
    print('PASS partial mesh tiles and second grid pass, 0–16385 rows', flush=True)


if __name__=='__main__':check()
