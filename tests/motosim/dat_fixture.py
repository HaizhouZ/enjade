# ruff: noqa: E741
"""Test-only driver for the production DAT geometry and first bound macros."""

import tilelang.language as T

from vertex_lab.common.fields import Field
from vertex_lab.common.views import local_arrays
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, SearchData
from vertex_lab.contact.dat_refine import DATCandidateDetectionAlgo
from vertex_lab.contact.views import DATPairData
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData


def pair_context(I, F, D, curve, geometry, coefficients, previous, next_, status, active, active_count):
    integration = IntegrationData(scalars=F, displacement=D, status=status)
    candidates = ContactCandidatesData(I, geometry, coefficients, active, active_count)
    iteration = DATIterationData()
    iteration.Previous = previous
    iteration.Next = next_
    body = RigidBodyStateData.__new__(RigidBodyStateData)
    body.curve = curve
    context = DATCandidateDetectionAlgo.__new__(DATCandidateDetectionAlgo)
    context.candidates = candidates
    context.search_data = SearchData()
    context.integration = integration
    context.body = body
    context.iteration = iteration
    return context


def prepare_pairs_program():
    worlds, n, ni, nf, cap, extent, curve_n = T.dynamic(
        "worlds n ni nf cap extent curve_n"
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, curve_n, 5), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Coefficients: T.Tensor((worlds, cap, 8), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        jobs: T.int32,
    ):
        context = pair_context(
            I, F, D, Curve, Geometry, Coefficients, Previous, Next,
            Status, Active, ActiveCount,
        )
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            for step in T.serial(T.ceildiv(I[w, Field.candidate_count], jobs * 128)):
                e = (step * jobs + block) * 128 + T.get_thread_binding()
                if e < I[w, Field.candidate_count]:
                    ids, owners = local_arrays(2, (4,), "int32")
                    c, gaps = local_arrays(2, (4,))
                    normal = T.alloc_local((3,), "float32")
                    for h in T.unroll(4):
                        ids[h] = I[w, I[w, Field.dat_candidates] + 5 * e + 1 + h]
                        owners[h] = ids[h]
                        if I[w, Field.dat_group] != 0:
                            owners[h] = I[w, I[w, Field.dat_group] + ids[h]]
                        if extent > n:
                            owner = I[w, I[w, Field.vertex_body] + ids[h]]
                            if owner >= 0:
                                owners[h] = n + owner
                    for k in T.unroll(3):
                        normal[k] = Geometry[w, e, k]
                    pair = DATPairData(
                        I[w, I[w, Field.dat_candidates] + 5 * e], c, gaps, owners, ids, normal
                    )
                    context.prepare_geometry(w, pair, e)
                    changed = T.alloc_local((1,), "bool")
                    context.accept(w, pair, changed)
                    if changed[0]:
                        slot = T.atomic_add(ActiveCount[w], 1, return_prev=True)
                        Active[w, slot] = e

    return main


def propagation(values, passes):
    """Bind the production refinement for a fixture's completed first pass."""
    from vertex_lab.aot.dispatch import programs
    from vertex_lab.common import runtime as gpu
    from vertex_lab.contact.runtime_dat import DATRefinementAlgo

    worlds = values["Next"].shape[0]
    vertices = values["Factors"].shape[1]
    capacity = values["Active"].shape[1]
    refinement = DATRefinementAlgo.__new__(DATRefinementAlgo)
    refinement.integration = IntegrationData(
        scalars=values["F"],
        positions=gpu.zeros((worlds, vertices, 3)),
        factors=values["Factors"],
        status=values["Count"],
    )
    refinement.candidates = ContactCandidatesData(
        values["I"], gpu.empty((worlds, capacity, 10)), values["Coefficients"],
        values["Active"], values["ActiveCount"],
    )
    refinement.iteration = DATIterationData()
    refinement.iteration.Previous = values["Previous"]
    refinement.iteration.Next = values["Next"]
    refinement.iteration.Caps = values["Caps"]
    refinement.body = RigidBodyStateData.__new__(RigidBodyStateData)
    refinement.body.factor = values["BodyFactors"]
    refinement.jobs = values["jobs"]
    kernels = programs().contact.dat_refine
    calls = ()
    if passes > 1:
        refinement.allocate_refinement_storage(gpu.empty)
        gather = kernels.bind_kernel_gather(refinement)
        calls = (
            kernels.bind_kernel_initialize_refinement(refinement),
            kernels.bind_kernel_index(refinement),
            kernels.bind_kernel_prefix(refinement),
            kernels.bind_kernel_bounds(refinement, True),
            gather,
        ) + (kernels.bind_kernel_bounds(refinement, False), gather) * (passes - 2)
    calls += (kernels.bind_kernel_publish(refinement, False),)

    def run():
        for call in calls:
            call()

    return run, refinement
