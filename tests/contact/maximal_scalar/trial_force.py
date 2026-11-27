"""Single local Coulomb proximal step on the completed FB trial (isolated flat sandwich)."""

import sys
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.cute.runtime import load_module

from vertex_lab.common.math import dot
from vertex_lab.common.views import local_arrays


@cute.kernel
def _correct(
    rows, status, inputs, state, data, compliance, trial, scale: cutlass.Float32
):
    lane = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    for i in cutlass.range(lane, status[0, 1], cute.arch.grid_dim()[0] * 128):
        slot = rows[0, i]
        if slot >= 0 and scale > 0:
            n, f, g, t = local_arrays(4)
            for k in cutlass.range_constexpr(3):
                n[k] = state[0, slot, 4 + k]
                f[k] = inputs[0, slot, 17 + k]
                g[k] = -data[0, k, slot]
            fn = dot(n, f)
            if fn > 0:
                for h in cutlass.range_constexpr(4):
                    v = inputs[0, slot, h].bitcast(cutlass.Int32)
                    if v >= 0:
                        for k in cutlass.range_constexpr(3):
                            g[k] += inputs[0, slot, 4 + h] * trial[0, v, k]
                sn = dot(n, g)
                s = scale * 0.5 * (compliance[0, slot, 0] + compliance[0, slot, 1])
                if s > 0:
                    for k in cutlass.range_constexpr(3):
                        t[k] = f[k] - fn * n[k] - (g[k] - sn * n[k]) / s
                    weight = min(
                        1.0,
                        data[0, 12, slot] * fn / max(cute.math.sqrt(dot(t, t)), 1e-30),
                    )
                    for k in cutlass.range_constexpr(3):
                        inputs[0, slot, 17 + k] = fn * n[k] + weight * t[k]


@cute.jit
def correct(
    rows: cute.Tensor,
    status: cute.Tensor,
    inputs: cute.Tensor,
    state: cute.Tensor,
    data: cute.Tensor,
    compliance: cute.Tensor,
    trial: cute.Tensor,
    scale: cutlass.Float32,
    stream: cuda.CUstream,
):
    _correct(rows, status, inputs, state, data, compliance, trial, scale).launch(
        grid=[min(64, cute.ceil_div(cute.size(rows, mode=[1]), 128)), 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


def install(s, scale, directory, export=False):
    from shared_scenes import gpu

    c, g = s.contact, s.integration
    assert not c.area_enabled and g.trial.shape[0] == 1
    args = (
        c.history.rows.as_cute(1),
        g.status.as_cute(1),
        c.inputs.as_cute(2),
        c.history.state.as_cute(2),
        c.history.data.as_cute(2),
        c.tangent_compliance.as_cute(2),
        g.trial.as_cute(2),
        float(scale),
    )
    if export:
        cute.compile(
            correct, *args, cuda.CUstream(0), options="--gpu-arch sm_89 --opt-level 2"
        ).export_to_c(str(directory), "trial_force")
        return
    module = load_module(str(directory / "trial_force.so"))
    s.dual_calls = (gpu.BoundLaunch(module["trial_force"], *args), *s.dual_calls)
    return module


if __name__ == "__main__":
    from shared_scenes import SANDWICH, fr

    sim = fr.Simulation(
        [fr.Model.load(SANDWICH)],
        dt=0.01,
        sweeps=20,
        gravity=(0, 0, -9.81),
        cache_capacity=16384,
        solver_options=fr.SolverSettings(
            inner=10, linesearch=True, affine_bodies=True, dat_max_passes=8
        ),
    )
    install(sim.solvers[0], 1.0, Path(sys.argv[1]), export=True)
