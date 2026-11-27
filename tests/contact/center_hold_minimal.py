"""GPU minimal-coordinate solve for the fixed-base 7R+2P central-grasp check."""

import ctypes as C

import numpy as np
from scipy.spatial.transform import Rotation

from vertex_lab.common import runtime as gpu
from vertex_lab.model.body_model import rotation


class Data(C.Structure):
    _fields_ = [("ns", C.c_int), ("iw", C.c_int)] + [
        (key, C.c_void_p)
        for key in (
            "tree kinds rows meta axis pivot pose basis a inv rhs solution residual soft "
            "direction J phys AJ K vec full small abd_mass diag"
        ).split()
    ]


class Inertia(C.Structure):
    _fields_ = [("h", C.c_double)] + [
        (key, C.c_void_p)
        for key in (
            "frames params state gravity force base inertia trial mass target bias "
            "external input left delta force_delta applied"
        ).split()
    ]


def _axes(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1)).as_matrix().T.ravel()


class Generalized:
    def __init__(self, solver, model, library, dt):
        assembly = solver.assembly.data
        bodies = solver.body_transition.data
        acceptance = solver.joint_acceptance
        ns = 3 * assembly.soft
        if (
            len(model.joints) != 9
            or bodies.parameters.shape != (1, 10, 11)
            or assembly.solution.numel() != ns + 120
            or solver.pcg.inner != 10
            or any(j.child != i + 1 for i, j in enumerate(model.joints))
        ):
            raise ValueError(
                "The central-grasp solver requires the 7R+2P Franka fixture"
            )

        self.axes = gpu.tensor(
            np.array(
                [rotation(j.parent_quaternion)[:, 2] for j in model.joints], np.float32
            )
        )
        self.pivots = gpu.tensor(
            np.array([j.parent_position for j in model.joints], np.float32)
        )
        self.frames = gpu.tensor(
            np.array(
                [
                    np.r_[
                        j.parent_position,
                        _axes(j.parent_quaternion),
                        j.child_position,
                        _axes(j.child_quaternion),
                    ]
                    for j in model.joints
                ],
                np.float64,
            )
        )

        self.work = [
            gpu.zeros(shape, dtype="float64")
            for shape in [
                (120, 9),
                (120, 9),
                (120, 9),
                (9, 9),
                (8, ns + 9),
                (2, ns + 120),
                10,
            ]
        ]
        self.mass_blocks = gpu.empty((10, 4, 4), dtype="float64")
        self.storage = [
            gpu.zeros(shape, dtype="float64")
            for shape in [
                (9, 9),
                9,
                9,
                9,
                18,
                (120, 9),
                (9, 9),
                9,
                (120, 9),
            ]
        ]
        system = (
            acceptance.Tree,
            acceptance.Kinds,
            assembly.rows,
            assembly.metadata,
            self.axes,
            self.pivots,
            bodies.trial,
            assembly.body_basis,
            assembly.coefficients,
            assembly.inverse,
            assembly.rhs,
            assembly.solution,
            assembly.residual,
            solver.pcg.soft_result,
            assembly.body_direction,
            *self.work,
            self.mass_blocks,
            assembly.diagnostic,
        )
        inertia = (
            self.frames,
            bodies.parameters,
            solver.joint.data.values,
            solver.integration.gravity,
            bodies.force,
            bodies.committed,
            bodies.inertia,
            bodies.trial,
            *self.storage,
        )
        self.data = Data(ns, assembly.inverse.shape[1], *(t.data_ptr() for t in system))
        self.extra = Inertia(dt, *(t.data_ptr() for t in inertia))
        self.bind(library)
        self.native.prepare_abd.argtypes = [Data, Inertia, C.c_void_p]
        self.native.prepare_abd.restype = None
        self.native.prepare_abd(
            self.data, self.extra, int(gpu.current_stream().cuda_stream)
        )

    def bind(self, library):
        self.native = C.CDLL(str(library))
        for fn in (self.native.generalized_solve, self.native.predict):
            fn.argtypes = [Data, Inertia, C.c_void_p]
            fn.restype = None

    def predict(self):
        self.native.predict(
            self.data, self.extra, int(gpu.current_stream().cuda_stream)
        )

    def solve(self):
        self.native.generalized_solve(
            self.data, self.extra, int(gpu.current_stream().cuda_stream)
        )


class Reduced(C.Structure):
    _fields_ = [
        (key, C.c_void_p)
        for key in "rows metadata offsets coefficients rhs inverse solution history".split()
    ]


class Resident:
    """Pack the reduced equation, run the existing cooperative AOT, lift its result."""

    @staticmethod
    def reserve_coefficients(assembly):
        # Keep original packed references valid and place joint coefficients
        # in a disjoint tail. Bind before either trajectory graph is captured.
        data = assembly.data
        size = data.coefficients.numel()
        storage = gpu.empty(size + 2 * (27 * data.soft + 81))
        if storage.numel() > 1 << 29:
            raise ValueError("Reduced BSR coefficients exceed encoded addresses")
        prefix = storage[:size]
        prefix.copy_(data.coefficients)
        data.coefficients = prefix
        assembly.bind()
        return storage

    def __init__(self, reduced, pcg, coefficients):
        from copy import copy
        import cuda.bindings.driver as cuda
        from vertex_lab.aot.dispatch import programs
        from vertex_lab.solver.pcg_step import PCGAlgo

        self.reduced = reduced
        full = pcg.assembly
        soft = full.soft
        n = 3 * soft + 9
        a = copy(full)
        a.bodies = 1
        a.body_dofs = 9
        a.rhs = gpu.empty(n, dtype="float64")
        a.residual = gpu.zeros((n // 3, 3, 1), dtype="float64")
        a.solution = gpu.zeros_like(a.residual)
        a.inverse = gpu.zeros((n, 9), dtype="float64")
        a.rows = gpu.zeros(4 * (soft + 4) + 1, dtype=gpu.int32)
        # Each soft row reserves its current width plus three joint blocks.
        capacity = full.metadata.shape[0] + 6 * soft + 9
        a.metadata = gpu.empty((capacity, 2), dtype=gpu.int32)
        a.coefficients = coefficients
        self.offsets = gpu.empty(soft, dtype=gpu.int32)
        self.pcg = PCGAlgo(
            a, inner=pcg.inner, residual_forwarding=pcg.residual_forwarding
        )
        programs().assembly.bsr.runtime.work_plan(
            a.bounds.as_cute(0),
            a.unit_start.as_cute(0),
            a.unit_size.as_cute(0),
            a.body_dofs,
            a.solver_soft,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        self.data = Reduced(
            *(
                t.data_ptr()
                for t in (
                    a.rows,
                    a.metadata,
                    self.offsets,
                    a.coefficients[full.coefficients.numel() :],
                    a.rhs,
                    a.inverse,
                    a.solution,
                    self.pcg.history,
                )
            )
        )
        for fn in (reduced.native.pack_resident, reduced.native.recover_resident):
            fn.argtypes = [Data, Inertia, Reduced, C.c_void_p]
            fn.restype = None

    def solve(self):
        reduced = self.reduced
        args = (
            reduced.data,
            reduced.extra,
            self.data,
            int(gpu.current_stream().cuda_stream),
        )
        reduced.native.pack_resident(*args)
        self.pcg.solve()
        reduced.native.recover_resident(*args)
