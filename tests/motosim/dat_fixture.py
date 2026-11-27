"""Test-only driver for the production DAT geometry and first bound macros."""
# ruff: noqa: E741

from cutlass import cute

from vertex_lab.contact.data import ContactCandidatesData, DATIterationData
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData


def propagation(values, passes):
    """Bind the production refinement for a fixture's completed first pass."""
    from vertex_lab.aot.dispatch import programs
    from vertex_lab.common import runtime as gpu
    from vertex_lab.contact.runtime_dat import DATRefinementAlgo

    worlds = values["Next"].shape[0]
    vertices = values["Factors"].shape[1]
    capacity = values["Active"].shape[1]
    refinement = DATRefinementAlgo.__new__(DATRefinementAlgo)
    refinement.integration = IntegrationData()
    refinement.integration.scalars = values["F"]
    refinement.integration.positions = gpu.zeros((worlds, vertices, 3))
    refinement.integration.factors = values["Factors"]
    refinement.integration.status = values["Count"]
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
    import cuda.bindings.driver as cuda

    if passes > 1:
        refinement.allocate_refinement_storage(gpu.empty)

    def run():
        if passes > 1:
            kernels.initialize_refinement(
                cute.runtime.from_dlpack(refinement.Counts).mark_layout_dynamic(leading_dim=refinement.Counts.ndim - 1),
                cute.runtime.from_dlpack(refinement.Cursor).mark_layout_dynamic(leading_dim=refinement.Cursor.ndim - 1),
                cute.runtime.from_dlpack(refinement.Dirty).mark_layout_dynamic(leading_dim=refinement.Dirty.ndim - 1),
                cute.runtime.from_dlpack(refinement.Offsets).mark_layout_dynamic(leading_dim=refinement.Offsets.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.Active).mark_layout_dynamic(leading_dim=refinement.candidates.Active.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.I).mark_layout_dynamic(leading_dim=refinement.candidates.I.ndim - 1),
                cute.runtime.from_dlpack(refinement.integration.status).mark_layout_dynamic(leading_dim=refinement.integration.status.ndim - 1),
                cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
                cuda.CUstream(gpu.current_stream().cuda_stream))
            kernels.index(
                cute.runtime.from_dlpack(refinement.Counts).mark_layout_dynamic(leading_dim=refinement.Counts.ndim - 1),
                cute.runtime.from_dlpack(refinement.Kind).mark_layout_dynamic(leading_dim=refinement.Kind.ndim - 1),
                cute.runtime.from_dlpack(refinement.Owners).mark_layout_dynamic(leading_dim=refinement.Owners.ndim - 1),
                cute.runtime.from_dlpack(refinement.Values).mark_layout_dynamic(leading_dim=refinement.Values.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.Active).mark_layout_dynamic(leading_dim=refinement.candidates.Active.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.ActiveCount).mark_layout_dynamic(leading_dim=refinement.candidates.ActiveCount.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.Coefficients).mark_layout_dynamic(leading_dim=refinement.candidates.Coefficients.ndim - 1),
                cute.runtime.from_dlpack(refinement.candidates.I).mark_layout_dynamic(leading_dim=refinement.candidates.I.ndim - 1),
                cute.runtime.from_dlpack(refinement.integration.factors).mark_layout_dynamic(leading_dim=refinement.integration.factors.ndim - 1),
                cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
                refinement.jobs,
                cuda.CUstream(gpu.current_stream().cuda_stream))
            kernels.prefix(
                cute.runtime.from_dlpack(refinement.Counts).mark_layout_dynamic(leading_dim=refinement.Counts.ndim - 1),
                cute.runtime.from_dlpack(refinement.Offsets).mark_layout_dynamic(leading_dim=refinement.Offsets.ndim - 1),
                cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
                cuda.CUstream(gpu.current_stream().cuda_stream))
            for iteration in range(passes - 1):
                kernels.bounds(
                    cute.runtime.from_dlpack(refinement.Bounds).mark_layout_dynamic(leading_dim=refinement.Bounds.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Cursor).mark_layout_dynamic(leading_dim=refinement.Cursor.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Dirty).mark_layout_dynamic(leading_dim=refinement.Dirty.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Entries).mark_layout_dynamic(leading_dim=refinement.Entries.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Kind).mark_layout_dynamic(leading_dim=refinement.Kind.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Offsets).mark_layout_dynamic(leading_dim=refinement.Offsets.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Owners).mark_layout_dynamic(leading_dim=refinement.Owners.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Values).mark_layout_dynamic(leading_dim=refinement.Values.ndim - 1),
                    cute.runtime.from_dlpack(refinement.candidates.ActiveCount).mark_layout_dynamic(leading_dim=refinement.candidates.ActiveCount.ndim - 1),
                    cute.runtime.from_dlpack(refinement.candidates.I).mark_layout_dynamic(leading_dim=refinement.candidates.I.ndim - 1),
                    cute.runtime.from_dlpack(refinement.integration.scalars).mark_layout_dynamic(leading_dim=refinement.integration.scalars.ndim - 1),
                    cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
                    cute.runtime.from_dlpack(refinement.iteration.Previous).mark_layout_dynamic(leading_dim=refinement.iteration.Previous.ndim - 1),
                    iteration == 0,
                    refinement.jobs,
                    cuda.CUstream(gpu.current_stream().cuda_stream))
                kernels.gather(
                    cute.runtime.from_dlpack(refinement.Bounds).mark_layout_dynamic(leading_dim=refinement.Bounds.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Counts).mark_layout_dynamic(leading_dim=refinement.Counts.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Dirty).mark_layout_dynamic(leading_dim=refinement.Dirty.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Entries).mark_layout_dynamic(leading_dim=refinement.Entries.ndim - 1),
                    cute.runtime.from_dlpack(refinement.Offsets).mark_layout_dynamic(leading_dim=refinement.Offsets.ndim - 1),
                    cute.runtime.from_dlpack(refinement.iteration.Caps).mark_layout_dynamic(leading_dim=refinement.iteration.Caps.ndim - 1),
                    cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
                    cute.runtime.from_dlpack(refinement.iteration.Previous).mark_layout_dynamic(leading_dim=refinement.iteration.Previous.ndim - 1),
                    cuda.CUstream(gpu.current_stream().cuda_stream))
        kernels.publish(
            cute.runtime.from_dlpack(refinement.body.factor).mark_layout_dynamic(leading_dim=refinement.body.factor.ndim - 1),
            cute.runtime.from_dlpack(refinement.candidates.I).mark_layout_dynamic(leading_dim=refinement.candidates.I.ndim - 1),
            cute.runtime.from_dlpack(refinement.integration.factors).mark_layout_dynamic(leading_dim=refinement.integration.factors.ndim - 1),
            cute.runtime.from_dlpack(refinement.iteration.Next).mark_layout_dynamic(leading_dim=refinement.iteration.Next.ndim - 1),
            cuda.CUstream(gpu.current_stream().cuda_stream))

    return run, refinement
