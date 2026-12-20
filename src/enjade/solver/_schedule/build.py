"""Build per-world state before binding kernels to the shared topology."""
from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

from enjade.assembly.bsr.step import AssemblyAlgo
from enjade.assembly.local_step import CompactLocalAlgo, PlaneStoreAlgo
from enjade.common import runtime as gpu
from enjade.common.state import Lifetime, binding_change, validate_layout
from enjade.contact.runtime import ContactAlgo
from enjade.model.rigid import AffineBodiesAlgo, RigidBody6DAlgo
from enjade.solver.dual_state_step import DualStateSolve, TrialLineSearchAlgo
from enjade.solver.episode import InitialMotion
from enjade.solver.pcg_step import PCGAlgo
from enjade.solver.world import RuntimeBatch

from .execution import Execution

if TYPE_CHECKING:
    from enjade.model.mpm_step import MPMAssemblyAlgo
    from enjade.solver.runtime import Simulation


def _prepare_batch(sim, world):
    batch = RuntimeBatch([world])
    batch.rigid_geometry_cache = sim.rigid_geometry_cache
    plane = PlaneStoreAlgo(batch, pdas=sim.pcg_options.pdas)
    batch.plane_data = plane.data
    contact = ContactAlgo(
        batch.worlds, batch.integration, plane.data, pdas=sim.pcg_options.pdas,
        cache_slack=sim.cache_slack, cache_capacity=sim.cache_capacity,
    )
    batch.contact_history = contact.history
    batch.contact_inputs = contact.inputs
    local = CompactLocalAlgo(batch)
    batch.local_data = local.data
    return batch, local, plane, contact


def _bind_bodies(batch, options):
    model = batch.worlds[0].model
    if not model.bodies:
        return None, None
    body_type = AffineBodiesAlgo if options.affine_bodies else RigidBody6DAlgo
    body = body_type(batch)
    batch.rigid_data = body.data
    if not model.joints:
        return body, None

    from enjade.model.joint_state import JointAlgo

    joint = JointAlgo(
        batch.worlds, integration=batch.integration, body_count=body.count,
        body_dofs=body.body_dofs, rigid=body.data,
    )
    body.joint_data = batch.joint_data = joint.data
    return body, joint


def _bind_system(batch, body, joint, options, width):
    world = batch.worlds[0]
    local = batch.local_data
    if options.pd_cloth:
        from enjade.solver.galerkin_step import prepare_pd

        prepare_pd(local, world)
    assembly_type: type[AssemblyAlgo] | type[MPMAssemblyAlgo] = AssemblyAlgo
    if world.model.mpm is not None:
        from enjade.model.mpm_step import MPMAssemblyAlgo

        assembly_type = MPMAssemblyAlgo
    assembly = assembly_type(
        batch.integration, contact_history=batch.contact_history,
        contact_inputs=batch.contact_inputs, local=local, plane=batch.plane_data,
        cursor=batch.cursor, degrees=batch.degrees, world=world,
        body=batch.rigid_data, joints=batch.joint_data,
        body_dofs=body.body_dofs if body is not None else 6,
    )
    pcg = PCGAlgo(
        assembly.data, options.inner, pcg_radius=options.pcg_radius,
        pcg_neighbors=options.pcg_neighbors, concurrent_batches=width,
        residual_forwarding=options.residual_forwarding,
    )
    if options.coarse_modes:
        from enjade.solver.galerkin_step import ClothGalerkin

        pcg.coarse = ClothGalerkin(pcg, world, options.coarse_modes, local, options.pd_cloth)
    if joint is not None:
        joint.bind_assembly(assembly.data)
    if body is not None:
        body.bind_assembly(assembly.data)
    return assembly, pcg


def _bind_solver(batch, local, plane, contact, *, options, width, fb_kernels):
    world = batch.worlds[0]
    body, joint = _bind_bodies(batch, options)
    assembly, pcg = _bind_system(batch, body, joint, options, width)
    if not assembly.data.is_mpm:
        assembly.bind(dynamic_pattern=contact.mesh_contacts)
    pages = contact.search_pages
    pages.query_plans = [
        world.preparation.query_plan(batch, i, pages)
        for i in range(len(world.tree_specs))
    ]
    pages.wide_trees = [
        world.preparation.wide_tree(batch, i, world.trees[i][0].view(batch.size, nodes, 4))
        for i, (_, nodes, _) in enumerate(world.tree_specs)
    ]
    owner = DualStateSolve(
        batch.integration, pcg, assembly, joint, local, plane, contact, body,
        dat_max_passes=options.dat_max_passes,
        joint_dat=options.joint_dat, point_dat=options.point_dat, refinement=options.refinement,
        hybrid_dat=options.hybrid_dat_coordinates is not None, fb_kernels=fb_kernels,
    )
    owner.initial_motion = InitialMotion.bind(batch)
    if options.linesearch:
        owner.linesearch = TrialLineSearchAlgo(
            world.model, assembly.data, pcg.soft_result, contact.mesh_contacts,
            batch.integration, batch.contact_history, batch.contact_inputs,
            batch.plane_data, batch.rigid_data, batch.joint_data, local.data, world.initial_dt,
            contact_compliance=contact.compliance,
            contact_tangent_compliance=contact.tangent_compliance,
            contact_area_weight=contact.area_weight,
            integral=options.linesearch_method == "integral",
            concurrent_batches=width,
        )
    return owner


def _bind_dat(owner, model, options):
    comparison = options.comparison
    if options.hybrid_dat_coordinates:
        from enjade.solver._hybrid_dat import bind

        return bind(
            owner, model, options.hybrid_dat_coordinates, options.record_dat_stats,
            jacobi_sweeps=comparison.hybrid_ubt_jacobi_sweeps,
            final_ubt=comparison.hybrid_final_ubt, joint_solver=comparison.hybrid_joint_solver,
            scalar_final=comparison.analytic_scalar_final,
            motion_bounds=comparison.analytic_motion_bounds,
            cloth_final_lp=options.cloth_final_lp,
        )
    return None


def _validate_batch(batch: RuntimeBatch, owner: DualStateSolve) -> None:
    """Check the active storage graph once, before publishing any binding."""
    world = batch.worlds[0]
    validate_layout(world, Lifetime.WORLD)
    validate_layout(world.model.data, Lifetime.WORLD)
    if world.contact_history is None or world.plane_history is None:
        raise RuntimeError("Missing contact history")
    validate_layout(world.contact_history, Lifetime.WORLD)
    validate_layout(world.plane_history, Lifetime.WORLD)
    if world.contact_sites is not None:
        validate_layout(world.contact_sites, Lifetime.WORLD)
    if world.model.mpm is not None:
        validate_layout(world.model.mpm, Lifetime.WORLD)
        validate_layout(owner.assembly.data.mpm_grid, Lifetime.SOLVER)
    validate_layout(batch, Lifetime.SOLVER)
    validate_layout(batch.integration, Lifetime.SOLVER)
    validate_layout(batch.plane_data, Lifetime.SOLVER)
    validate_layout(batch.local_data, Lifetime.SOLVER)
    validate_layout(batch.local_data.plan, Lifetime.SOLVER)
    if batch.rigid_data is not None:
        validate_layout(batch.rigid_data, Lifetime.SOLVER)
    if batch.joint_data is not None:
        validate_layout(batch.joint_data, Lifetime.SOLVER)
    validate_layout(owner.assembly.data, Lifetime.SOLVER)
    validate_layout(owner.assembly.material, Lifetime.SOLVER)
    validate_layout(owner.pcg.workspace, Lifetime.SOLVER)
    validate_layout(owner.dat, Lifetime.SOLVER)
    validate_layout(owner.dat.search_data, Lifetime.SOLVER)
    validate_layout(owner.dat.iteration, Lifetime.SOLVER)
    validate_layout(owner.dat.candidates, Lifetime.SOLVER)
    owner.pcg.validate_bindings()
    owner.validate_bindings()


def _retain_rigid_geometry(cache, batches):
    # A geometry key can have multiple point sets. Only keep the tensors
    # referenced by this generation, including worlds that kept their solver.
    live = {id(b.rigid_data.points) for b in batches if b.rigid_data is not None}
    for key, entries in tuple(cache.items()):
        entries[:] = [entry for entry in entries if id(entry[1]) in live]
        if not entries:
            del cache[key]
    for batch in batches:
        batch.rigid_geometry_cache = cache


def rebuild_solver(sim: Simulation, index=None):
    options = sim.pcg_options
    if options is None:
        raise RuntimeError("Missing solver settings")
    worlds = sim.worlds
    sim._validate_solver_configuration((w.model for w in worlds), options)
    if index is None:
        # Synchronous step reads a single status allocation for all worlds.
        sim._status = (gpu.stack([w.count for w in worlds]) if len(worlds) > 1
                       else worlds[0].count.view(1, 3))
        sim._batch_streams = [gpu.Stream() for _ in worlds[:-1]]
        sim._using_ccd = options.comparison.global_ccd
        batches: list[RuntimeBatch] = []
        solvers: list[DualStateSolve] = []
        indices: range | tuple[int] = range(len(worlds))
        execution = Execution(sim, options)
    else:
        # A live world's contact epochs and BSR row layout must stay together.
        # Keep its solver, device pointers and counter views intact.
        batches = sim.runtime_batches.copy()
        solvers = sim._solvers.copy()
        indices = (index,)
        execution = Execution(sim, options, previous=sim._execution)

    fb_kernels = None
    if options.cloth_only_fb_offset:
        from enjade.solver._hybrid_dat.force_gap import cloth_fb_kernels

        fb_kernels = cloth_fb_kernels()
    for i in indices:
        world = worlds[i]
        world._owner = weakref.ref(sim)
        world._access = sim._access
        world.count = sim._status[i]
        settings = execution.settings[world]
        batch, local, plane, contact = _prepare_batch(sim, world)
        owner = _bind_solver(batch, local, plane, contact, options=settings,
                             width=execution.width, fb_kernels=fb_kernels)
        if sim._coarse_enabled:
            owner.pcg.solve = owner.pcg.coarse.solve
        owner.bind_acceptance(_bind_dat(owner, world.model, settings),
                              use_ccd=sim._using_ccd, record_stats=settings.record_dat_stats)
        execution.bind(owner, world)
        _validate_batch(batch, owner)
        if index is None:
            batches.append(batch)
            solvers.append(owner)
        else:
            batches[i], solvers[i] = batch, owner

    execution.validate_bindings()
    sim.preparation.finish(batches)
    # MPM particles outlive their solver. Publish surface views together only
    # after all batches have succeeded, so a rejected build keeps the old views.
    particle_assemblies = [a for i in indices if (a := solvers[i]._mpm) is not None]
    embeddings = [a.mpm.embedding_state for a in particle_assemblies]
    with binding_change(sim, *embeddings):
        for state, assembly in zip(embeddings, particle_assemblies, strict=True):
            state.positions = assembly.surface_positions
            validate_layout(state, Lifetime.WORLD)
        # Peers retain the assembled material version even after input edits.
        sim._assembled_revisions = tuple(
            version for batch in batches for version in batch.local_data.material_revisions
        )
        sim._generation = object()
        sim._episode_reset = None
        sim._capture = None
        sim._execution = execution
        sim.runtime_batches, sim._solvers = batches, solvers
    _retain_rigid_geometry(sim.rigid_geometry_cache, batches)
    if index is not None:
        sim._status[index].zero_()
        execution.counters[index].zero_()
    return sim
