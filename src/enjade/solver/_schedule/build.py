"""Build per-world state before binding kernels to the shared topology."""
from __future__ import annotations

from typing import TYPE_CHECKING

from enjade.aot.dispatch import programs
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
        cache_slack=sim.cache_slack,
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


def _bind_system(batch, body, joint, options) -> tuple[AssemblyAlgo, PCGAlgo]:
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
        sections=world.model.rod_sections, scratch=world.scratch,
        pcg_neighbors=options.pcg_neighbors, budget=world.mesh_budget,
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


def _bind_solver(batch, local, plane, contact, *, options, fb_kernels) -> DualStateSolve:
    world = batch.worlds[0]
    body, joint = _bind_bodies(batch, options)
    assembly, pcg = _bind_system(batch, body, joint, options)
    assembly.bind(assembly.data.is_mpm, dynamic_pattern=contact.mesh_contacts or bool(world.model.fem_spares))
    pages = contact.search_pages
    pages.query_plans = [
        world.preparation.query_plan(batch, i, pages)
        for i in range(len(world.tree_specs))
    ]
    pages.wide_trees = [
        world.preparation.wide_tree(batch, i, world.trees[i][0].view(batch.size, nodes, 4))
        for i, (_, nodes, _) in enumerate(world.tree_specs)
    ]
    limited = world.mesh_budget.standalone_grid_limits(world.model)
    mixed = bool(limited and world.mesh_budget.requires_local_grid_contact(world.model))
    if mixed and (not contact.mesh_contacts or options.hybrid_dat_coordinates != "unit"):
        raise RuntimeError("Missing required local grid DAT binding")
    owner = DualStateSolve(
        batch.integration, pcg, assembly, joint, local, plane, contact, body,
        dat_max_passes=options.dat_max_passes,
        joint_dat=options.joint_dat and world.model.mpm is None,
        point_dat=options.point_dat and world.model.mpm is None, refinement=options.refinement,
        hybrid_dat=options.hybrid_dat_coordinates is not None and not limited,
        mixed_grid_dat=mixed, fb_kernels=fb_kernels,
    )
    if limited:
        from enjade.solver.mpm_grid import GridLimits
        owner.grid_limits = GridLimits(owner, world.model, spatial=mixed)
        if not contact.mesh_contacts and not world.model.bodies and not world.model.mpm.fem_count:
            # The lifted plane inequalities have already bounded each
            # contribution. Avoid sending every particle to one atomicMin.
            # ANCHOR_ACCEPT still independently verifies every endpoint.
            dat = owner.dat
            dat.initializers = (dat._bind("initialize_dat"),)
            publish = (dat._bind("header", (), dat.search_data.capacity, refresh=True),
                       dat._bind("publish", refresh=True))
            dat.search = {False: publish, True: publish}
    owner.initial_motion = InitialMotion.bind(batch)
    law = world.model.plasticity
    if law is not None:
        from math import prod

        from enjade.common.fields import Field

        plan = batch.local_data.plan
        state = batch.integration
        # Assembly reads packed shell elements and unpacked tet poses.
        buffers = [plan.elements, plan.edge_angles, world.plastic_strain]
        for field, values in ((Field.tri_poses, world.model.data.tri_poses),
                              (Field.edge_rest_angle, world.model.data.edge_rest_angle),
                              (Field.edge_bending_properties, world.model.data.edge_bending_properties),
                              (Field.tet_poses, world.model.data.tet_poses)):
            start = int(world.header[field])
            buffers.append(world.scalars[start:start + prod(values.shape)])
        owner.plastic_reset = tuple((b, b.clone()) for b in buffers if b.numel())
        owner.plastic_step = gpu.BoundLaunch(
            programs().assembly.local.plastic, state.integers.as_cute(1),
            state.scalars.as_cute(1), state.positions.as_cute(2),
            plan.elements.as_cute(1), plan.edge_angles.as_cute(1), plan.scales.as_cute(0),
            state.status.as_cute(1), world.plastic_strain.as_cute(0),
            (law.yield_stress or 0.0) / world.model.units_per_meter, law.hardening / world.model.units_per_meter,
            -1.0 if law.yield_strain is None else law.yield_strain,
            -1.0 if law.yield_angle is None else law.yield_angle,
            *(law.fiber_yield or (-1.0, -1.0)), law.crease_softening, law.rate,
        )
    if options.linesearch:
        owner.linesearch = TrialLineSearchAlgo(
            world.model, assembly.data, pcg.soft_result, contact.mesh_contacts,
            batch.integration, batch.contact_history, batch.contact_inputs,
            batch.plane_data, batch.rigid_data, batch.joint_data, local.data, world.initial_dt,
            contact_compliance=contact.compliance,
            contact_tangent_compliance=contact.tangent_compliance,
            contact_area_weight=contact.area_weight,
            integral=options.linesearch_method == "integral",
            budget=world.mesh_budget,
        )
    return owner


def _bind_dat(owner, model, options):
    comparison = options.comparison
    if owner.grid_limits is not None:
        if owner.grid_limits.spatial:
            from enjade.solver.mpm_grid import bind_mixed_dat

            return bind_mixed_dat(owner, model, options.record_dat_stats)
        return lambda: dict(dat_solver="local grid projection with scalar DAT verification",
                            lp_coordinates=None, final_rows=0)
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


def refresh_materials(sim: Simulation, changed):
    """Repack rest data. Connectivity, contact rows and solver workspaces stay live."""
    from collections import Counter
    from copy import copy

    from enjade.assembly.plan import CompactMaterialPlanAlgo
    from enjade.model.mesh import equal, sum_value, tensor
    from enjade.solver.galerkin_step import prepare_pd
    from .assembly import AssemblyPlan

    # Validate every replacement before publishing one. PD transforms elements
    # but can still share the original scales and angles across worlds.
    pending = []
    for i in changed:
        w = sim.worlds[i]
        if not w.has_solid:
            continue
        owner = sim._solvers[i]
        options = sim._execution.settings[w]
        local = copy(owner.local.data)
        local.plan = CompactMaterialPlanAlgo(sim.runtime_batches[i]).data
        if options.pd_cloth:
            prepare_pd(local, w)
        coarse = owner.pcg.coarse
        basis = coarse.prepare_basis(w, local, options.pd_cloth) if coarse is not None else None
        reinforced = bool(local.plan.tri_count and sum_value(tensor(w.model.data.tri_materials)[:, 3:]) > 0)
        pending.append((i, w, owner, local.plan, basis, reinforced))

    users = Counter(id(b.local_data.plan.edge_angles) for b in sim.runtime_batches)
    recapture = []
    for i, w, owner, plan, basis, reinforced in pending:
        local = owner.local.data
        old = local.plan
        assembly = owner.assembly
        shared = users[id(old.edge_angles)] > 1
        detach = shared and not (
            equal(old.elements.view("int32"), plan.elements.view("int32"))
            and equal(old.edge_angles, plan.edge_angles)
            and (not hasattr(plan, "scales") or equal(old.scales, plan.scales))
        )
        if detach:
            users[id(old.edge_angles)] -= 1
            local.plan = plan
        elif not shared:
            old.elements.copy_(plan.elements)
            old.edge_angles.copy_(plan.edge_angles)
            if hasattr(plan, "scales"):
                old.scales.copy_(plan.scales)
        if hasattr(plan, "material_error"):
            local.error.copy_(plan.material_error)
        # Episode tables hold the addresses of these snapshots. Never replace
        # the tensors or let a later reset restore the previous material.
        for dst, initial in owner.plastic_reset:
            if dst is not w.plastic_strain:
                initial.copy_(dst)
        if w.fem_topology is not None:
            for dst, initial in w.fem_topology.initial:
                if dst is old.elements:
                    initial.copy_(dst)
        new_basis = basis is not None and owner.pcg.coarse.basis.data_ptr() != basis.data_ptr()
        if new_basis:
            owner.pcg.coarse.set_basis(basis)
        variant = reinforced != assembly.material.reinforced
        if variant:
            assembly.material = copy(assembly.material)
            assembly.material.reinforced = reinforced
            assembly.bind_material()
            options = sim._execution.settings[w]
            owner.assembly_plan = AssemblyPlan.bind(
                owner, hybrid_dat=options.hybrid_dat_coordinates is not None and owner.grid_limits is None,
                joint_dat=options.joint_dat and w.mpm is None)
        if detach or variant:
            assembly.bind_factors()
            if owner.refinement is not None:
                owner.refinement.bind_force()
        if detach or variant or new_basis:
            recapture.append(i)
        local.material_revisions = (w.material_revision,)
    sim.preparation.finish(sim.runtime_batches)
    sim._assembled_revisions = sim._material_revisions()
    return recapture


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
        execution = Execution(sim, options, previous=sim._execution, edited=index)

    fb_kernels = None
    if options.cloth_only_fb_offset:
        from enjade.solver._hybrid_dat.force_gap import cloth_fb_kernels

        fb_kernels = cloth_fb_kernels()
    for i in indices:
        world = worlds[i]
        world._using_ccd = sim._using_ccd
        world._cloth_fb = options.cloth_only_fb_offset
        world._access = sim._access
        world.count = sim._status[i]
        if not world.has_solid:
            continue
        settings = execution.settings[world]
        batch, local, plane, contact = _prepare_batch(sim, world)
        owner = _bind_solver(batch, local, plane, contact, options=settings,
                             fb_kernels=fb_kernels)
        if sim._coarse_enabled:
            owner.pcg.correction = owner.pcg.coarse
        owner.bind_acceptance(_bind_dat(owner, world.model, settings),
                              use_ccd=sim._using_ccd, record_stats=settings.record_dat_stats)
        execution.bind(owner, world)
        if world.model.rod_sections is None:
            from .materials import bind_resident
            bind_resident(owner)
        _validate_batch(batch, owner)
        if index is None:
            batches.append(batch)
            solvers.append(owner)
        else:
            batches[i], solvers[i] = batch, owner

    execution.bind_frames(sim, (solvers[i] if w.has_solid else None for i, w in enumerate(worlds)), index)
    sim.preparation.finish(batches)
    # MPM particles outlive their solver. Publish surface views together only
    # after all batches have succeeded, so a rejected build keeps the old views.
    particle_assemblies = [a for i in indices if worlds[i].has_solid and (a := solvers[i]._mpm) is not None]
    embeddings = [a.mpm.embedding_state for a in particle_assemblies]
    with binding_change(sim, *embeddings):
        for state, assembly in zip(embeddings, particle_assemblies, strict=True):
            state.positions = assembly.surface_positions
            validate_layout(state, Lifetime.WORLD)
        # Peers retain the assembled material version even after input edits.
        sim._assembled_revisions = tuple(
            w.material_revision if not w.has_solid else batches[i].local_data.material_revisions[0]
            for i, w in enumerate(worlds)
        )
        sim._generation = object()
        sim._episode_reset = None
        sim._capture = None
        sim._execution = execution
        sim.runtime_batches, sim._solvers = batches, solvers
        if index is None:
            from .materials import bind_world

            for i, w in enumerate(worlds):
                if w.model.assets is not None or w.model.fluid is not None:
                    bind_world(sim, i)
    _retain_rigid_geometry(sim.rigid_geometry_cache, batches)
    if index is not None:
        sim._status[index].zero_()
        execution.counters[index].zero_()
    return sim
