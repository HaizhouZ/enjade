"""Fixed cloth topology basis and a current-operator Galerkin initial guess."""

import ctypes
import json
import weakref
from copy import copy
from functools import lru_cache

import cuda.bindings.driver as cuda

from enjade.aot.dispatch import artifact_directory, programs
from enjade.aot.install import artifact_path
from enjade.common import runtime as gpu
from enjade.common.prepare import scan
from enjade.model.mesh import equal, rigid_edges, tensor


def prepare_pd(local, world):
    # The initialization cache also serves ordinary-Hessian worlds.
    plan = copy(local.plan)
    plan.elements = plan.elements.clone()
    error = gpu.zeros(1, dtype=gpu.int32)
    programs().solver.galerkin.pd_elements(
        plan.elements.as_cute(1),
        world.rest.as_cute(1),
        plan.tri_count,
        error.as_cute(0),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    status = int(error.item())
    if status:
        raise ValueError(
            "PD requires positive membrane shear stiffness for nonzero bulk stiffness"
            if status == 1
            else "Degenerate rest triangle in PD bending"
        )
    local.plan = plan


@lru_cache(maxsize=1)
def _library():
    directory = artifact_directory("pcg_artifacts")
    entry = json.loads((directory / "manifest.json").read_text())["kernels"]["galerkin"]
    lib = ctypes.CDLL(str(artifact_path(directory, entry)))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.vertex_galerkin_create.argtypes = [integer, ptr]
    lib.vertex_galerkin_create.restype = ptr
    lib.vertex_galerkin_destroy.argtypes = [ptr]
    lib.vertex_galerkin_destroy.restype = None
    lib.vertex_galerkin_spectrum.argtypes = [ptr, ptr, integer, integer, ptr, ptr, ptr]
    lib.vertex_galerkin_solve.argtypes = [ptr, ptr, integer, integer, integer] + [
        ptr
    ] * 8
    lib.vertex_galerkin_restore_rigid.argtypes = [ptr, ptr] + [integer] * 3 + [ptr] * 4
    return lib


class ClothGalerkin:
    def __init__(self, pcg, world, modes):
        self.pcg = pcg
        system = pcg.assembly
        self.dofs = system.rhs.numel()
        self.dimension = 3 * modes
        self.matrix = gpu.empty((self.dimension, self.dimension))
        self.weights = gpu.empty(self.dimension)
        self.info = gpu.zeros(1, dtype=gpu.int32)
        self.original = gpu.empty_like(system.rhs)
        self.correction = gpu.empty(3 * system.soft)
        self.lib = _library()
        self.handle = self.lib.vertex_galerkin_create(
            self.dimension, self.matrix.data_ptr()
        )
        if not self.handle:
            raise RuntimeError("Cannot allocate the GPU Galerkin solver")
        weakref.finalize(self, self.lib.vertex_galerkin_destroy, self.handle)
        model = world.model
        flags = tensor(model.data.particle_flags, gpu.int32)[: system.soft]
        triangles = tensor(model.data.tri_indices, gpu.int32)
        cache = world.preparation.cloth_bases
        candidates = (cache[model],) if model in cache else tuple(cache.values())
        for cached_flags, cached_triangles, basis in candidates:
            if (
                len(basis) >= modes
                and equal(flags, cached_flags)
                and equal(triangles, cached_triangles)
            ):
                break
        else:
            basis = self._basis(flags, triangles, modes)
            cached_flags, cached_triangles = flags.clone(), triangles.clone()
        cache[model] = cached_flags, cached_triangles, basis
        self.basis = basis[:modes]
        self.image = gpu.empty((3, self.dimension, self.dofs // 3))
        kernels = programs().solver.galerkin
        self.action = gpu.BoundLaunch.from_arguments(
            kernels.action,
            lambda: (
                system.rows.as_cute(0),
                system.metadata.as_cute(1),
                system.coefficients.as_cute(0),
                system.inverse.as_cute(1),
                system.unit_start.as_cute(0),
                system.diagnostic.as_cute(1),
                self.basis.as_cute(1),
                self.image.as_cute(2),
            ),
        )
        self.publish = gpu.BoundLaunch.from_arguments(
            kernels.publish,
            lambda: (
                self.original.as_cute(0),
                system.rhs.as_cute(0),
                system.solution.as_cute(2),
                pcg.soft_result.as_cute(1),
                self.correction.as_cute(0),
                self.info.as_cute(0),
                system.diagnostic.as_cute(1),
                system.inverse.as_cute(1),
                system.soft,
            ),
        )
        self.solve_arguments = tuple(
            t.data_ptr()
            for t in (
                self.basis,
                self.image,
                self.matrix,
                system.rhs,
                self.weights,
                self.correction,
                self.info,
                self.original,
            )
        )

    def _basis(self, flags, triangles, modes):
        n = self.pcg.assembly.soft
        offsets = gpu.zeros(n + 1, dtype=gpu.int32)
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        kernels = programs().solver.galerkin
        kernels.free_vertices(
            triangles.as_cute(1), flags.as_cute(0), offsets.as_cute(0), stream
        )
        scan(offsets, inplace=True)
        free = int(offsets[n : n + 1].item())
        if modes > free:
            raise ValueError("coarse_modes exceeds the number of free cloth vertices")
        edges = rigid_edges(triangles, 0)
        matrix = gpu.zeros((free, free))
        kernels.laplacian(
            edges.as_cute(1), offsets.as_cute(0), matrix.as_cute(1), stream
        )
        eigenvalues = gpu.empty(free)
        status = self.lib.vertex_galerkin_spectrum(
            self.handle,
            int(stream),
            free,
            modes,
            matrix.data_ptr(),
            eigenvalues.data_ptr(),
            self.info.data_ptr(),
        )
        if status:
            raise RuntimeError(f"GPU cloth topology eigensolve failed at stage {status}")
        info = int(self.info.item())
        if info:
            raise RuntimeError(f"GPU cloth topology eigensolve returned info={info}")
        basis = gpu.empty((modes, n))
        kernels.expand(matrix.as_cute(1), offsets.as_cute(0), basis.as_cute(1), stream)
        return basis

    def prepare(self):
        self.action()
        status = self.lib.vertex_galerkin_solve(
            self.handle,
            int(gpu.current_stream().cuda_stream),
            self.dofs // 3,
            self.pcg.assembly.soft,
            self.dimension // 3,
            *self.solve_arguments,
        )
        if status:
            raise RuntimeError(f"GPU Galerkin solve failed ({status})")

    def preserve_rigid_load(self):
        """Keep a load added to the rigid rows during the inner solve."""
        system = self.pcg.assembly
        status = self.lib.vertex_galerkin_restore_rigid(
            self.handle, int(gpu.current_stream().cuda_stream), self.dofs // 3,
            system.soft, self.dimension, self.image.data_ptr(), self.weights.data_ptr(),
            system.rhs.data_ptr(), self.original.data_ptr(),
        )
        if status:
            raise RuntimeError(f"GPU Galerkin rigid load recovery failed ({status})")

    def solve(self):
        self.prepare()
        self.pcg._solve()
        self.publish()
