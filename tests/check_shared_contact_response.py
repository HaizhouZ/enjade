"""Physical normal forms, saturated tangent and history transport contracts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import cutlass
from cutlass import cute
from cutlass.cute import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.response import (
    projected_force, project_recovered_force, warmstart_force,
)
from check_normal_complementarity import reference
from vertex_lab.common.fields import Field
from vertex_lab.common.views import leading_slice
from vertex_lab.solver.data import IntegrationData
from vertex_lab.assembly.data import PlaneStateData
from cuda.bindings import driver as cuda


@cute.kernel
def history_probe(inplace: cutlass.Constexpr, X: cute.Tensor, Flags: cute.Tensor, Y: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        i = block * 32 + lane
        if i < cute.size(X,mode=[0]):
            h = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
            old = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            n = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            f = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            for k in cutlass.range_constexpr(4):
                h[k] = X[i, k]
            for k in cutlass.range_constexpr(3):
                old[k] = X[i, 4+k]
                n[k] = X[i, 7+k]
            stiffness = warmstart_force(
                h, old, n, Flags[i, 0] != 0, Flags[i, 1],
                (X[i, 10], X[i, 11], X[i, 12], X[i, 13]),
                h if inplace else f, Flags[i, 2] != 0,
            )
            for k in cutlass.range_constexpr(3):
                Y[i, k] = h[k] if inplace else f[k]
            Y[i, 3] = stiffness
            Y[i, 4] = 0.0


@cute.jit
def launch_history(inplace: cutlass.Constexpr, X: cute.Tensor, Flags: cute.Tensor, Y: cute.Tensor, stream: cuda.CUstream):
    history_probe(inplace, X, Flags, Y).launch(grid=(cute.ceil_div(cute.size(X, mode=[0]),32),1,1),block=(32,1,1),stream=stream)


def cone(force, normal, friction):
    ln = normal @ force
    tangent = force - ln * normal
    ln = max(0., ln)
    return ln*normal + tangent*min(1., friction*ln/max(np.linalg.norm(tangent), 1e-30))


def check_responses():
    from check_normal_complementarity import check_force_rows
    check_force_rows()


def check_history():
    rng = np.random.default_rng(166)
    count = 256
    x = np.zeros((count, 16), "float32")
    x[:, :3] = rng.normal(size=(count, 3))*3
    x[:, 3] = rng.uniform(0, 1e4, count)
    x[:, 4:7] = [0, 0, 1]
    normals = rng.normal(size=(count, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:8] = [0, 0, 1]
    x[:, 7:10] = normals
    x[:, 10:14] = [.5, .95, .99, 1000]
    x[:8, :3] = [2, 0, 3]
    x[:8, 3] = 2000
    x[8, :3] = [2, 0, 0]
    flags = rng.integers(0, 2, (count, 3), dtype=np.int32)
    flags[:8] = [(live, first, preserve) for live in (0, 1) for first in (0, 1) for preserve in (0, 1)]
    x[:, 14] = rng.uniform(0, 20, count)
    x[:8, 14] = 7
    expected = np.zeros((count, 5))
    for i, row in enumerate(x.astype(float)):
        h, old, n = row[:4], row[4:7], row[7:10]
        mu, alpha, gamma, initial = row[10:14]
        live, first, preserve = flags[i]
        expected[i, 3] = initial
        if live and old@n > .5:
            ln = max(0., h[:3]@old)
            t = h[:3]-ln*old
            t -= (t@n)*n
            t *= min(1., mu*ln/max(np.linalg.norm(t), 1e-30))
            decay = alpha*gamma if first and not(preserve and ln > 0) else 1.
            expected[i, :3] = decay*(ln*n+t)
            expected[i, 3] = max(initial, h[3]*(gamma if first else 1.))
    values = []
    for inplace in (False, True):
        tensor = gpu.tensor(x)
        out = gpu.zeros((count, 5))
        flag_tensor = gpu.tensor(flags)
        args = [t.as_cute(t.ndim-1) for t in (tensor, flag_tensor, out)]
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        cute.compile(launch_history, inplace, *args, stream)(*args, stream)
        values.append(out.numpy())
        np.testing.assert_array_equal(tensor.numpy(), x)
        np.testing.assert_allclose(values[-1], expected, atol=1e-3, rtol=2e-6)
    np.testing.assert_array_equal(*values)
    np.testing.assert_array_equal(values[0][4], values[0][5])
    np.testing.assert_allclose(values[0][6, :3], .95*.99*values[0][7, :3], atol=1e-6)
    assert values[0][6, 3] == values[0][7, 3]
    print("PASS 256 history cases: frame/outer, loaded/zero/new/invalid, common cone, unchanged tangent penalty, in-place/out-of-place equality")


def check_plane_entry():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "body"))
    from check_plane_force_history import run
    worlds = 4
    layout = np.zeros((worlds, 65), np.int32)
    layout[:, Field.particle_flags] = 64
    layout[:, 64] = 1
    layout[:, Field.contact_normal_form] = [1,2,1,2]
    layout[:, Field.preserve_contact_force] = [0,1,1,0]
    table = np.zeros((worlds,1,22), "float32")
    table[:,0,[2,6]] = 1
    table[:,0,3] = .002
    table[:,0,8:15] = [.5,0,.95,0,.99,1000,.01]
    history = np.tile(np.array([1,0,3,2000], "float32")[None,None,:,None],(1,1,1,worlds))
    active = np.array([1,1,1,0], "int32").reshape(1,1,worlds)
    normals = np.tile([[[0.,0.,1.]]], (worlds,1,1)).astype("float32")
    arrays = [layout,np.zeros((worlds,4),"float32"),np.zeros((worlds,3),"float32"),
              np.zeros((worlds,3),"int32"),table,active,history,np.ones((1,1,worlds),"float32"),
              np.zeros((1,1,3,worlds),"float32"),normals]
    tensors = [gpu.tensor(x) for x in arrays]
    run(True,tensors)
    expected = np.array([[.9405,0,2.8215,1980],[1,0,3,1980],[1,0,3,1980],[0,0,0,1000]])
    np.testing.assert_allclose(tensors[6].numpy()[0,0].T, expected, atol=1e-6)
    np.testing.assert_array_equal(tensors[7].numpy(),0)
    from vertex_lab.model.scene import ContactSettings
    from dataclasses import asdict
    for decay in (False, True):
        settings = ContactSettings(force_decay=decay)
        settings.validate()
        assert ContactSettings(**asdict(settings)).force_decay is decay
        assert settings.packed() == ContactSettings().packed()
    print("PASS four-world plane frame entry, force decay, zero depth and serialized settings")


def check_preparation_identity():
    from vertex_lab.common.prepare import InitializationAlgo
    from vertex_lab.model.scene import Model
    model = Model.mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]],
                       collision_thickness=.0005)
    preparation = InitializationAlgo()
    assert model.contact.normal_form == "fb" and not model.contact.force_decay
    model.contact.normal_form = "minmap"
    model.contact.force_decay = True
    old = preparation.identify(model, model.rest, .01, 1024)
    model.contact.force_decay = False
    new = preparation.identify(model, model.rest, .01, 1024)
    assert old != new, "Different force-history policies must not share input headers"
    model.contact.force_decay = True
    assert preparation.identify(model, model.rest, .01, 1024) == old
    for form in ("fb",):
        model.contact.normal_form = form
        model.contact.validate()
        assert preparation.identify(model, model.rest, .01, 1024) != old
    model.contact.normal_form = "minmap"
    assert preparation.identify(model, model.rest, .01, 1024) == old
    print("PASS preparation identity distinguishes decay and normal forms, reuses identical settings")



def check_plane_recovery():
    from vertex_lab.aot.dispatch import programs
    kernel = programs().contact.recovery.planes(0,False)
    n = 6
    header = np.zeros((1, 65), 'int32')
    header[0, Field.collision_thickness] = 3*n
    header[0, Field.contact_area_enabled] = 1
    header[0, Field.contact_area] = 4*n
    scalars = np.zeros((1, 5*n), 'float32')
    scalars[0, 4*n:] = [1, .2, 3, 1, 1, 1]
    points = np.zeros((1, n, 3), 'float32')
    points[0, :, 2] = [-.001, .002, -.002, 0, .004, -.001]
    direction = np.zeros((n, 3, 1), 'float32')
    direction[:, 0, 0] = .0001
    direction[:, 2, 0] = [.0002, -.0003, .0001, -.0001, 0, .001]
    table = np.zeros((1, 1, 22), 'float32')
    table[0, 0, 2] = 1
    table[0, 0, 8] = .5
    table[0, 0, 9] = .1
    state = np.zeros((1, n, 4, 1), 'float32')
    state[0, :, 0, 0], state[0, :, 2, 0], state[0, :, 3, 0] = .3, 7, 1000
    seed = np.array([0, 2, .1, 0, 0, 4], 'float32').reshape(1, n, 1)
    compliance = np.full((1, n, 1), .001, 'float32')
    data = {
        'integration.integers': header, 'integration.scalars': scalars,
        'integration.trial': points, 'assembly.displacement': direction,
        'plane.table': table, 'plane.state': state, 'plane.depth': np.zeros((1, n, 1), 'float32'),
        'plane.active': np.ones((1, n, 1), 'int32'), 'plane.compliance': compliance,
        'plane.tangent_compliance': np.full((1,n,2,1),.001,'float32'), 'plane.recovered': np.zeros((1, n, 3, 1), 'float32'),
    }
    args = {key: gpu.tensor(value) for key, value in data.items()}
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args['integration.integers'].copy_(header)
        keys = ("integration.integers", "integration.trial", "assembly.displacement", "integration.scalars",
                "plane.table", "plane.active", "plane.state", "plane.depth", "plane.compliance",
                "plane.tangent_compliance", "plane.recovered")
        kernel(*(args[name].as_cute(args[name].ndim-1) for name in keys),
               None,None,None,None,None,cuda.CUstream(gpu.current_stream().cuda_stream))
        actual = args['plane.recovered'].numpy()[0, :, :, 0]
        for i in range(n):
            gap, p, scale = float(points[0, i, 2]), float(state[0,i,2,0]), float(compliance[0, i, 0])*float(scalars[0, 4*n+i])
            from fb_reference import reference as physical
            F,K,*_=physical(np.array([gap,0.,0.]),np.full(3,scale),np.array([7.,0.,-.3]),.5,fb=form==2)
            fn,kn,tangent,kt=F[0],K[0],-F[2],K[2]
            eta = .1 if fn > 0 and gap < 0 else 0.
            f = np.array([tangent-kt*float(direction[i, 0, 0]), 0,
                          fn-eta*gap-(kn+eta)*float(direction[i, 2, 0])])
            expected = cone(f, np.array([0, 0, 1]), .5)
            np.testing.assert_allclose(actual[i], expected, rtol=3e-5, atol=3e-5)
        np.testing.assert_array_equal(args['plane.state'].numpy(), state)
    print('PASS actual plane recovery: physical history, area compliance, saturated tangent, damping and selected displacement')


def check_native_runtime():
    from vertex_lab.model.scene import Model, ContactSettings
    from vertex_lab.solver.runtime import Simulation, SolverSettings
    for area in (0., .01):
        model=Model.mesh([[0,0,.0001],[.1,0,.0001],[0,.1,.0001]],[[0,1,2]],
                         planes=[(0,0,1,0)],collision_thickness=.00005,contact=ContactSettings(normal_form='fb',force_decay=False,reference_area=area))
        # Reference-area contact retains its existing no-line-search boundary.
        sim=Simulation([model],dt=.01,sweeps=5,solver_options=SolverSettings(inner=10,linesearch=area == 0.))
        sim.graph=None
        solver=sim.solvers[0]
        assert not hasattr(solver.contact.history,'normal_multiplier')
        assert not hasattr(solver.plane.data,'normal_multiplier')
        sim.step()
        assert np.isfinite(sim.worlds[0].positions()).all()
        assert np.isfinite(solver.plane.data.state.numpy()).all()
        print('PASS native FB complete one-step wiring, area=',area)


if __name__ == "__main__":
    check_responses()
    check_history()
    check_plane_entry()
    check_plane_recovery()
    check_preparation_identity()
    check_native_runtime()
