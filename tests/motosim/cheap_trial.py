# ruff: noqa: E741
"""Opt-in experiment: frozen bulk/tangent quadratic plus piecewise normal work.

Contract: docs/contracts/cheap-trial-globalization-experiment.md.
No installation or alternative scheduler is added to production.
"""

import torch
import tilelang.language.common as T
from vertex_lab.tile_backend import jit
from vertex_lab.tile_body_math import point_direction

ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)


@T.macro
def normal_correction(h, s, lam, kn, relaxation, tangent, alpha, out):
    eff0 = T.if_then_else(h < 0, h, h - relaxation)
    next_h = h - alpha * s
    eff1 = T.if_then_else(next_h < 0, next_h, next_h - relaxation)
    fn0 = T.max(0.0, lam + kn * eff0)
    fn1 = T.max(0.0, lam + kn * eff1)
    offset0 = T.max(0.0, lam)
    offset1 = T.max(0.0, lam - kn * relaxation)
    correction = (offset0 - offset1) * (offset0 + offset1) / (2 * kn)
    work = (fn1 - fn0) * (fn1 + fn0) / (2 * kn) + correction * (
        T.float32(next_h >= 0) - T.float32(h >= 0)
    )
    out[0] = work + alpha * fn0 * s - 0.5 * alpha * alpha * tangent * s * s


@jit
def make_scores(W, n, soft_n, bodies, ni, cap, planes, layout, jobs):
    size = soft_n + 2 * bodies

    @T.prim_func
    def main(
        AllI: T.Tensor((W, ni), "int32"),
        Q: T.Tensor((W, n, 3), "float32"),
        Pose: T.Tensor((W, bodies, 7), "float32"),
        D: T.Tensor((size, 3, W), "float32"),
        RHS: T.Tensor((size, 3, W), "float32"),
        R: T.Tensor((size, 3, W), "float32"),
        Counts: T.Tensor((W, 3), "int32"),
        Rows: T.Tensor((W, cap), "int32"),
        Ids: T.Tensor((W, 4, cap), "int32"),
        Weights: T.Tensor((W, 4, cap), "float32"),
        Data: T.Tensor((W, 16, cap), "float32"),
        State: T.Tensor((W, 4, cap), "float32"),
        Response: T.Tensor((W, 5, cap), "float32"),
        PlaneState: T.Tensor((max(1, planes), n, 4, W), "float32"),
        PlaneActive: T.Tensor((max(1, planes), n, W), "int32"),
        PlaneDepth: T.Tensor((max(1, planes), n, W), "float32"),
        PlaneTable: T.Tensor((W, max(1, planes), 22), "float32"),
        Parts: T.Tensor((W, jobs, 16), "float32"),
    ):
        with T.Kernel(jobs, W, threads=128) as (block, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            X = T.make_tensor(Q.access_ptr("rw", offset=w * n * 3), (n, 3), "float32")
            accum = T.alloc_fragment((128, 16), "float32")
            reduced = T.alloc_fragment((16,), "float32")
            for lane in T.Parallel(128):
                local = T.alloc_local((16,), "float32")
                for a in T.unroll(16):
                    local[a] = 0
                for step in T.serial(T.ceildiv(size, jobs * 128)):
                    v = (step * jobs + block) * 128 + lane
                    if v < size:
                        for k in T.unroll(3):
                            local[14] += RHS[v, k, w] * D[v, k, w]
                            local[15] += (RHS[v, k, w] - R[v, k, w]) * D[v, k, w]
                for step in T.serial(T.ceildiv(Counts[w, 1] + n * planes, jobs * 128)):
                    row = (step * jobs + block) * 128 + lane
                    if row < Counts[w, 1] + n * planes:
                        h = T.alloc_var("float32", init=0)
                        s = T.alloc_var("float32", init=0)
                        lam = T.alloc_var("float32", init=0)
                        kn = T.alloc_var("float32", init=1)
                        relaxation = T.alloc_var("float32", init=0)
                        tangent = T.alloc_var("float32", init=0)
                        valid = T.alloc_var("bool", init=False)
                        normal = T.alloc_local((3,), "float32")
                        direction = T.alloc_local((3,), "float32")
                        if row < Counts[w, 1]:
                            e = Rows[w, row]
                            h = Data[w, 15, e]
                            kn = State[w, 3, e]
                            relaxation = Data[w, 14, e]
                            tangent = Response[w, 3, e] + Response[w, 4, e]
                            for k in T.unroll(3):
                                normal[k] = Data[w, 3 + k, e]
                                lam += normal[k] * State[w, k, e]
                            for corner in T.unroll(4):
                                v = Ids[w, corner, e]
                                if v >= 0:
                                    point_direction(
                                        v,
                                        I,
                                        layout,
                                        X,
                                        Pose,
                                        D,
                                        w,
                                        soft_n,
                                        bodies,
                                        direction,
                                    )
                                    for k in T.unroll(3):
                                        h -= (
                                            Weights[w, corner, e]
                                            * normal[k]
                                            * Q[w, v, k]
                                        )
                                        s += (
                                            Weights[w, corner, e]
                                            * normal[k]
                                            * direction[k]
                                        )
                            valid = kn > 0
                        else:
                            p = (row - Counts[w, 1]) // n
                            v = (row - Counts[w, 1]) % n
                            if PlaneActive[p, v, w] != 0:
                                h = PlaneTable[w, p, 3]
                                kn = PlaneState[p, v, 3, w]
                                relaxation = PlaneTable[w, p, 10] * PlaneDepth[p, v, w]
                                point_direction(
                                    v,
                                    I,
                                    layout,
                                    X,
                                    Pose,
                                    D,
                                    w,
                                    soft_n,
                                    bodies,
                                    direction,
                                )
                                for k in T.unroll(3):
                                    normal[k] = PlaneTable[w, p, k]
                                    h -= normal[k] * Q[w, v, k]
                                    s += normal[k] * direction[k]
                                    lam += normal[k] * PlaneState[p, v, k, w]
                                fn = T.max(
                                    0.0,
                                    lam + kn * T.if_then_else(h < 0, h, h - relaxation),
                                )
                                tangent = T.if_then_else(fn > 0, kn, 0.0)
                                valid = kn > 0
                        if valid:
                            work = T.alloc_local((1,), "float32")
                            for a in T.unroll(8):
                                normal_correction(
                                    h,
                                    s,
                                    lam,
                                    kn,
                                    relaxation,
                                    tangent,
                                    1.0 / (1 << a),
                                    work,
                                )
                                local[a] += work[0]
                for a in T.unroll(16):
                    accum[lane, a] = local[a]
            T.reduce_sum(accum, reduced, dim=0)
            for a in T.Parallel(16):
                Parts[w, block, a] = reduced[a]

    return main


@jit
def make_select(W, n, soft_n, bodies, jobs, sweeps):
    size = soft_n + 2 * bodies

    @T.prim_func
    def main(
        Parts: T.Tensor((W, jobs, 16), "float32"),
        D: T.Tensor((size, 3, W), "float32"),
        Output: T.Tensor((W, n, 3), "float32"),
        Scores: T.Tensor((W, 8), "float32"),
        Trace: T.Tensor((W, sweeps, 3), "float32"),
        Diagnostic: T.Tensor((W, 3), "int32"),
        outer: T.int32,
    ):
        with T.Kernel(W, threads=128) as w:
            sums = T.alloc_shared((16,), "float32")
            chosen = T.alloc_shared((1,), "float32")
            for a in T.Parallel(16):
                value = T.alloc_var("float32", init=0)
                for j in T.serial(jobs):
                    value += Parts[w, j, a]
                sums[a] = value
            T.sync_threads()
            for lane in T.Parallel(128):
                if lane == 0:
                    best = T.alloc_var("float32", init=0)
                    alpha = T.alloc_var("float32", init=0)
                    for a in T.unroll(8):
                        step = 1.0 / (1 << a)
                        score = (
                            -step * sums[14] + 0.5 * step * step * sums[15] + sums[a]
                        )
                        Scores[w, a] = score
                        if not T.call_extern("bool", "isfinite", score):
                            T.atomic_add(Diagnostic[w, 2], 1)
                        if score < best:
                            best, alpha = score, step
                    chosen[0] = alpha
                    Trace[w, outer, 0] = alpha
                    Trace[w, outer, 1] = best
                    Trace[w, outer, 2] = sums[14]
            T.sync_threads()
            for step in T.serial(T.ceildiv(size, 128)):
                for lane in T.Parallel(128):
                    v = step * 128 + lane
                    if v < size:
                        for k in T.unroll(3):
                            D[v, k, w] *= chosen[0]
                            if v < soft_n:
                                Output[w, v, k] *= chosen[0]

    return main


class CheapTrial:
    def __init__(self, batch, sweeps):
        self.batch = batch
        self.pcg = pcg = batch.compact_local.pcg
        self.dual = dual = batch.nonlocal_step
        bodies = batch.rigid_bodies
        if bodies is None:
            raise ValueError("This experiment currently requires explicit bodies")
        self.outer = 0
        self.enabled = True
        self.rhs = torch.zeros_like(pcg.residual)
        self.jobs = max(1, 32 // batch.size)
        self.parts = torch.zeros((batch.size, self.jobs, 16), device="cuda")
        self.scores = torch.zeros((batch.size, 8), device="cuda")
        self.trace = torch.zeros((batch.size, sweeps, 3), device="cuda")
        for world in batch.worlds:
            if (
                world.model.contact.damping != 0
                or world.model.contact.plane_damping > 0
            ):
                raise ValueError("Cheap trial experiment requires zero contact damping")
        w = batch.worlds[0]
        n, ns, B, W = w.n, bodies.soft_n, bodies.count, batch.size
        planes = dual.complete.plane.planes
        config = dict(W=W, n=n, soft_n=ns, bodies=B, jobs=self.jobs)
        self.evaluate = make_scores(
            **config,
            ni=w.ni,
            cap=w.cap,
            planes=planes,
            layout=batch.compact_local.layout,
        )
        self.select = make_select(**config, sweeps=sweeps)
        v = batch.compact_local.values
        self.eval_args = (
            batch.args[0].view(W, w.ni),
            dual.trial,
            bodies.trial,
            pcg.displacement,
            self.rhs,
            pcg.residual,
            v["ContactCounts"],
            v["SlotRows"],
            v["SlotIds"],
            v["SlotWeights"],
            v["ContactData"],
            v["SlotState"],
            v["ContactResponse"],
            v["PlaneState"],
            v["PlaneActive"],
            v["PlaneDepth"],
            v["PlaneTable"],
            self.parts,
        )
        self.select_args = (
            self.parts,
            pcg.displacement,
            dual.state_args[3],
            self.scores,
            self.trace,
            pcg.diagnostic,
        )
        for name in ("rhs", "parts", "scores", "trace"):
            batch.storage["experiment_cheap_trial_" + name] = getattr(self, name)
        self.original_init, self.original_begin, self.original_state = (
            pcg.initialize,
            pcg.begin_frame,
            dual.state,
        )
        pcg.initialize = self.initialize
        pcg.begin_frame = self.begin_frame
        dual.state = self.state

    def initialize(self, *args):
        self.original_init(*args)
        with torch.cuda.nvtx.range("experiment/cheap_trial/save_rhs"):
            self.rhs.copy_(self.pcg.residual)

    def begin_frame(self):
        self.original_begin()
        self.outer = 0

    def state(self, mode):
        if mode == "trial_step" and self.enabled:
            with torch.cuda.nvtx.range("experiment/cheap_trial/scores"):
                self.evaluate(*self.eval_args)
            with torch.cuda.nvtx.range("experiment/cheap_trial/select"):
                self.select(*self.select_args, self.outer)
        if mode == "trial_step":
            self.outer += 1
        self.original_state(mode)


def install(sim, sweeps):
    if sim.graph is not None or sim.time != 0:
        raise ValueError("Install cheap trial before stepping and graph capture")
    return [CheapTrial(batch, sweeps) for batch in sim.runtime_batches]
