"""Build per-world state before binding kernels to the shared topology."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import NDArray

from enjade.api.world import RigidGeometryCache, RuntimeBatch
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import local_kernels
from enjade.core.lifecycle import device_edit
from enjade.core.state import (
    Bindings,
    Lifetime,
    ManagedState,
    binding_change,
    validate_layout,
)
from enjade.domains.rigid.rigid import AffineBodiesAlgo, RigidBody6DAlgo
from enjade.execution.dual_state_step import DualStateSolve, TrialLineSearchAlgo
from enjade.execution.episode import InitialMotion
from enjade.execution.scheduler.execution import Execution
from enjade.interactions.contact.runtime import ContactAlgo
from enjade.solver.assembly.bsr.step import AssemblyAlgo
from enjade.solver.assembly.local_step import CompactLocalAlgo, PlaneStoreAlgo
from enjade.solver.pcg.pcg_step import PCGAlgo

if TYPE_CHECKING:
    from enjade.api.simulation import Simulation
    from enjade.api.world import World
    from enjade.core.layout.plan import CompactMaterialData
    from enjade.domains.mpm.particles import MPMEmbeddingAlgo
    from enjade.execution.settings import SolverSettings
    from enjade.interactions.joint.joint_state import JointAlgo
    from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo


def _prepare_batch(
    sim: Simulation, world: World[gpu.Tensor]
) -> tuple[RuntimeBatch, CompactLocalAlgo, PlaneStoreAlgo, ContactAlgo]:
    options = sim.pcg_options
    if options is None:
        raise RuntimeError("Cannot bind a solid batch before resolving solver options")
    batch = RuntimeBatch([world])
    batch.rigid_geometry_cache = sim.rigid_geometry_cache
    plane = PlaneStoreAlgo(batch, pdas=options.pdas)
    batch.plane_data = plane.data
    contact = ContactAlgo(
        world,
        batch.integration,
        plane.data,
        pdas=options.pdas,
        cache_slack=sim.cache_slack,
    )
    batch.contact_history = contact.history
    batch.contact_inputs = contact.inputs
    local = CompactLocalAlgo(batch)
    batch.local_data = local.data
    return batch, local, plane, contact


def _bind_bodies(
    batch: RuntimeBatch, options: SolverSettings
) -> tuple[AffineBodiesAlgo | RigidBody6DAlgo | None, JointAlgo | None]:
    model = batch.worlds[0].model
    if not model.bodies:
        return None, None
    body_type = AffineBodiesAlgo if options.affine_bodies else RigidBody6DAlgo
    body = body_type(batch)
    batch.rigid_data = body.data
    if not model.joints:
        return body, None

    from enjade.interactions.joint.joint_state import JointAlgo

    joint = JointAlgo(
        batch.worlds[0],
        integration=batch.integration,
        body_count=body.count,
        body_dofs=body.body_dofs,
        rigid=body.data,
    )
    body.joint_data = batch.joint_data = joint.data
    return body, joint


def _bind_system(
    batch: RuntimeBatch,
    body: AffineBodiesAlgo | RigidBody6DAlgo | None,
    joint: JointAlgo | None,
    options: SolverSettings,
) -> tuple[AssemblyAlgo | MPMAssemblyAlgo, PCGAlgo]:
    world = batch.worlds[0]
    local = batch.local_data
    if options.pd_cloth:
        from enjade.solver.preconditioner.galerkin_step import prepare_pd

        prepare_pd(local, world)
    assembly_type: type[AssemblyAlgo | MPMAssemblyAlgo] = AssemblyAlgo
    if world.model.mpm is not None:
        from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

        assembly_type = MPMAssemblyAlgo
    assembly = assembly_type(
        batch.integration,
        contact_history=batch.contact_history,
        contact_inputs=batch.contact_inputs,
        local=local,
        plane=batch.plane_data,
        cursor=batch.cursor,
        degrees=batch.degrees,
        world=world,
        body=batch.rigid_data,
        joints=batch.joint_data,
        body_dofs=body.body_dofs if body is not None else 6,
    )
    pcg = PCGAlgo(
        assembly.data,
        options.inner,
        pcg_radius=options.pcg_radius,
        sections=world.model.rod_sections,
        scratch=world.scratch,
        pcg_neighbors=options.pcg_neighbors,
        budget=world.mesh_budget,
        residual_forwarding=options.residual_forwarding,
    )
    if options.coarse_modes:
        from enjade.solver.preconditioner.galerkin_step import ClothGalerkin

        pcg.coarse = ClothGalerkin(
            pcg, world, options.coarse_modes, local, options.pd_cloth
        )
    if joint is not None:
        joint.bind_assembly(assembly.data)
    if body is not None:
        body.bind_assembly(assembly.data)
    return assembly, pcg


def _bind_solver(
    batch: RuntimeBatch,
    local: CompactLocalAlgo,
    plane: PlaneStoreAlgo,
    contact: ContactAlgo,
    *,
    options: SolverSettings,
) -> DualStateSolve:
    world = batch.worlds[0]
    body, joint = _bind_bodies(batch, options)
    assembly, pcg = _bind_system(batch, body, joint, options)
    assembly.bind(assembly.data.is_mpm, dynamic_pattern=contact.mesh_contacts)
    pages = contact.search_pages
    pages.query_plans = [
        world.preparation.query_plan(batch, i, pages)
        for i in range(len(world.tree_specs))
    ]
    pages.wide_trees = [
        world.preparation.wide_tree(
            batch, i, world.trees[i][0].view(batch.size, nodes, 4)
        )
        for i, (_, nodes, _) in enumerate(world.tree_specs)
    ]
    if world.mesh_budget is None:
        raise RuntimeError("Solid world has no mesh budget")
    limited = world.mesh_budget.standalone_grid_limits(world.model)
    mixed = bool(limited and world.mesh_budget.requires_local_grid_contact(world.model))
    if mixed and (
        not contact.mesh_contacts or options.hybrid_dat_coordinates != "unit"
    ):
        raise RuntimeError("Missing required local grid DAT binding")
    owner = DualStateSolve(
        batch.integration,
        pcg,
        assembly,
        joint,
        local,
        plane,
        contact,
        body,
        dat_max_passes=options.dat_max_passes,
        joint_dat=options.joint_dat and world.model.mpm is None,
        point_dat=options.point_dat and world.model.mpm is None,
        refinement=options.refinement,
        hybrid_dat=options.hybrid_dat_coordinates is not None and not limited,
        mixed_grid_dat=mixed,
    )
    if limited:
        from enjade.solver.hybrid_dat.grid import GridLimits

        assert world.model.mpm is not None
        owner.grid_limits = GridLimits(owner, world.model, spatial=mixed)
        if (
            not contact.mesh_contacts
            and not world.model.bodies
            and not world.model.mpm.fem_count
        ):
            # The lifted plane inequalities have already bounded each
            # contribution. Avoid sending every particle to one atomicMin.
            # ANCHOR_ACCEPT still independently verifies every endpoint.
            dat = owner.dat
            dat.initializers = (dat.bind(dat.refinement.initialize_dat),)
            publish = (
                dat.bind(dat.refinement.header, dat.search_data.capacity, refresh=True),
                dat.bind(dat.refinement.publish, refresh=True),
            )
            dat.search = {False: publish, True: publish}
    owner.initial_motion = InitialMotion.bind(
        batch.rigid_data, batch.joint_data, batch.worlds[0].body_dofs
    )
    law = world.model.plasticity
    if law is not None:
        from math import prod

        from enjade.core.fields.spec import Field

        plan = batch.local_data.plan
        state = batch.integration
        # Assembly reads packed shell elements and unpacked tet poses.
        buffers = [plan.elements, plan.edge_angles, world.plastic_strain]
        for field, values in (
            (Field.tri_poses, world.model.data.tri_poses),
            (Field.edge_rest_angle, world.model.data.edge_rest_angle),
            (Field.edge_bending_properties, world.model.data.edge_bending_properties),
            (Field.tet_poses, world.model.data.tet_poses),
        ):
            start = int(world.header[field])
            buffers.append(world.scalars[start : start + prod(values.shape)])
        owner.plastic_reset = tuple((b, b.clone()) for b in buffers if b.numel())
        owner.plastic_step = gpu.BoundLaunch(
            local_kernels().kernel.assembly_local_plastic,
            state.integers.as_cute(1),
            state.scalars.as_cute(1),
            state.positions.as_cute(2),
            plan.elements.as_cute(1),
            plan.edge_angles.as_cute(1),
            plan.scales.as_cute(0),
            state.status.as_cute(1),
            world.plastic_strain.as_cute(0),
            (law.yield_stress or 0.0) / world.model.units_per_meter,
            law.hardening / world.model.units_per_meter,
            -1.0 if law.yield_strain is None else law.yield_strain,
            -1.0 if law.yield_angle is None else law.yield_angle,
            *(law.fiber_yield or (-1.0, -1.0)),
            law.crease_softening,
            law.rate,
        )
    if options.linesearch:
        owner.linesearch = TrialLineSearchAlgo(
            world.model,
            assembly.data,
            pcg.soft_result,
            contact.mesh_contacts,
            batch.integration,
            batch.contact_history,
            batch.contact_inputs,
            batch.plane_data,
            batch.rigid_data,
            batch.joint_data,
            local.data,
            world.initial_dt,
            contact_compliance=contact.compliance,
            contact_tangent_compliance=contact.tangent_compliance,
            contact_area_weight=contact.area_weight,
            integral=options.linesearch_method == "integral",
            budget=world.mesh_budget,
        )
    return owner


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


def _retain_rigid_geometry(cache: RigidGeometryCache, batches: list[RuntimeBatch]):
    # A geometry key can have multiple point sets. Only keep the tensors
    # referenced by this generation, including worlds that kept their solver.
    live = {id(b.rigid_data.points) for b in batches if b.rigid_data is not None}
    for key, entries in tuple(cache.items()):
        entries[:] = [entry for entry in entries if id(entry[1]) in live]
        if not entries:
            del cache[key]
    for batch in batches:
        batch.rigid_geometry_cache = cache


def set_iteration_budget(sim: Simulation, outer: int, options: SolverSettings):
    settings = {
        w: replace(bound, inner=options.inner)
        for w, bound in sim.execution.settings.items()
    }
    pcgs = [owner.pcg for owner in sim.execution.solvers]
    grids = [
        o.mpm_assembly.solid_grid
        for o in sim.execution.solvers
        if o.mpm_assembly is not None
    ]
    with edit_bindings(sim, sim.execution, *pcgs, *grids):
        sim.sweeps = outer
        sim.pcg_options = options
        sim.execution.settings = settings
        for pcg in pcgs:
            pcg.set_inner(options.inner)


@contextmanager
def edit_bindings(sim: Simulation, *owners: ManagedState[Bindings]):
    """Settle previous frames before beginning an atomic live rebind."""
    run = sim.device_run
    if run is not None:
        run.check_current()
        run.settle()
        if sim.failed:
            raise ValueError("Reset the failed simulation before changing the solver")
    else:
        sim.check_ready()
    # A failed capture must keep the completed frame clock and old graph.
    participants = () if run is None else (run,)
    with binding_change(sim, *participants, *owners):
        yield
        if run is not None:
            run.capture_frames()


def material_edits(sim: Simulation, selected: gpu.Tensor | NDArray[np.bool_]):
    changed = [
        i
        for i, w in enumerate(sim.worlds)
        if w.material_revision != sim.assembled_revisions[i]
    ]
    if isinstance(selected, gpu.Tensor):
        with allow_host_comm(reason="Resolve selected material edits before rebinding"):
            selected = selected.numpy() != 0
    if not selected[changed].all():
        raise RuntimeError("Include all worlds with material changes in the reset")
    return changed


def refresh_materials(sim: Simulation, changed: list[int]):
    """Repack rest data. Connectivity, contact rows and solver workspaces stay live."""
    # Resizing already packed the affected worlds.
    changed = [
        i
        for i in changed
        if sim.worlds[i].material_revision != sim.assembled_revisions[i]
    ]
    from collections import Counter
    from copy import copy

    from enjade.core.layout.mesh import equal, sum_value, tensor
    from enjade.execution.scheduler.assembly import AssemblyPlan
    from enjade.solver.preconditioner.galerkin_step import prepare_pd

    # Validate every replacement before publishing one. PD transforms elements
    # but can still share the original scales and angles across worlds.
    pending: list[
        tuple[
            int,
            World[gpu.Tensor],
            DualStateSolve,
            CompactMaterialData[gpu.Tensor, int],
            gpu.Tensor | None,
            bool,
        ]
    ] = []
    for i in changed:
        w = sim.worlds[i]
        if not w.has_solid:
            continue
        owner = sim.execution.solvers[i]
        options = sim.execution.settings[w]
        local = copy(owner.local.data)
        local.plan = sim.runtime_batches[i].prepare_materials()
        if options.pd_cloth:
            prepare_pd(local, w)
        coarse = owner.pcg.coarse
        basis = (
            coarse.prepare_basis(w, local, options.pd_cloth)
            if coarse is not None
            else None
        )
        reinforced = bool(
            local.plan.tri_count
            and sum_value(tensor(w.model.data.tri_materials)[:, 3:]) > 0
        )
        pending.append((i, w, owner, local.plan, basis, reinforced))

    users = Counter(id(b.local_data.plan.edge_angles) for b in sim.runtime_batches)
    recapture: list[int] = []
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
        new_basis = False
        if basis is not None:
            coarse = owner.pcg.coarse
            assert coarse is not None
            new_basis = coarse.basis.data_ptr() != basis.data_ptr()
            if new_basis:
                coarse.set_basis(basis)
        variant = reinforced != assembly.material.reinforced
        if variant:
            assembly.material = copy(assembly.material)
            assembly.material.reinforced = reinforced
            assembly.bind_material()
            options = sim.execution.settings[w]
            owner.assembly_plan = AssemblyPlan.bind(
                owner,
                hybrid_dat=options.hybrid_dat_coordinates is not None
                and owner.grid_limits is None,
                joint_dat=options.joint_dat and w.mpm is None,
            )
        if detach or variant:
            assembly.bind_factors()
            if owner.refinement is not None:
                owner.refinement.bind_force()
        if detach or variant or new_basis:
            recapture.append(i)
        local.material_revisions = (w.material_revision,)
    sim.preparation.finish(sim.runtime_batches)
    sim.assembled_revisions = sim.material_revisions()
    return recapture


@contextmanager
def binding_transaction(sim: Simulation):
    sim.stream_order.acquire()
    existing = sim.worlds
    embeddings = [w.mpm.embedding_state for w in existing if w.mpm is not None]
    with device_edit() as undo, binding_change(sim, *existing, *embeddings):
        sim.preparation = sim.preparation.fork()
        sim.rigid_geometry_cache = {
            k: v.copy() for k, v in sim.rigid_geometry_cache.items()
        }
        for world in existing:
            world.preparation = sim.preparation
        yield undo


@contextmanager
def solver_update(
    sim: Simulation,
    index: int | None = None,
    *,
    undo: list[tuple[gpu.Tensor, gpu.Tensor]] | None = None,
):
    """Keep existing world handles and graph bindings usable on a failed build."""
    if sim.pcg_options is None:
        yield
        rebuild_solver(sim)
        return
    existing = sim.worlds
    with binding_transaction(sim) if undo is None else nullcontext(undo) as journal:
        # Buffers written during assembly construction journal their
        # overlapping live ranges at the point of reservation.
        edited = range(len(existing)) if index is None else (index,)
        for i in edited:
            w = existing[i]
            w.scratch_storage = w.scratch_storage.copy()
            w.binding_undo = journal
            if index is not None:
                for live in (w.count, sim.execution.counters[i]):
                    journal.append((live, live.clone()))
            if w.has_solid:
                rigid = sim.runtime_batches[i].rigid_data
                if rigid is not None:
                    journal.append((rigid.curve, rigid.curve.clone()))
                    if index is not None:
                        journal.append((rigid.motion, rigid.motion.clone()))
        yield journal
        rebuild_solver(sim, index)
        for i in edited:
            existing[i].binding_undo = None


def rebuild_solver(sim: Simulation, index: int | None = None):
    options = sim.pcg_options
    if options is None:
        raise RuntimeError("Missing solver settings")
    worlds = sim.worlds
    from enjade.execution.settings import validate_solver_configuration

    validate_solver_configuration((w.model for w in worlds), options)
    if index is None:
        # Synchronous step reads a single status allocation for all worlds.
        batch_status = (
            gpu.stack([w.count for w in worlds])
            if len(worlds) > 1
            else worlds[0].count.view(1, 3)
        )
        batch_streams = tuple(gpu.Stream() for _ in worlds[:-1])
        sim.using_ccd = options.comparison.global_ccd
        batches: list[RuntimeBatch] = []
        solvers: list[DualStateSolve] = []
        indices: range | tuple[int] = range(len(worlds))
        execution = Execution(sim, options)
    else:
        # A live world's contact epochs and BSR row layout must stay together.
        # Keep its solver, device pointers and counter views intact.
        batch_status = sim.execution.batch_status
        batch_streams = sim.execution.batch_streams
        batches = sim.runtime_batches.copy()
        solvers = list(sim.execution.solvers)
        indices = (index,)
        execution = Execution(sim, options, previous=sim.execution, edited=index)
    execution.batch_status = batch_status
    execution.batch_streams = batch_streams

    for i in indices:
        world = worlds[i]
        world.using_ccd = sim.using_ccd
        world.cloth_fb = options.cloth_only_fb_offset
        world.stream_order = sim.stream_order
        world.count = execution.batch_status[i]
        if not world.has_solid:
            continue
        settings = execution.settings[world]
        batch, local, plane, contact = _prepare_batch(sim, world)
        owner = _bind_solver(batch, local, plane, contact, options=settings)
        if sim.coarse_enabled:
            owner.pcg.correction = owner.pcg.coarse
        from enjade.solver.hybrid_dat import bind

        owner.bind_acceptance(
            bind(owner, world.model, settings),
            use_ccd=sim.using_ccd,
            record_stats=settings.record_dat_stats,
        )
        execution.bind(owner, world)
        if world.model.rod_sections is None:
            from enjade.api.domain_bindings import bind_resident

            bind_resident(owner, world)
        _validate_batch(batch, owner)
        if index is None:
            batches.append(batch)
            solvers.append(owner)
        else:
            batches[i], solvers[i] = batch, owner

    execution.solvers = tuple(solvers)
    execution.bind_frames(sim, index)
    sim.preparation.finish(batches)
    # MPM particles outlive their solver. Publish surface views together only
    # after all batches have succeeded, so a rejected build keeps the old views.
    particle_assemblies: list[MPMAssemblyAlgo] = []
    embeddings: list[MPMEmbeddingAlgo] = []
    for i in indices:
        if not worlds[i].has_solid:
            continue
        particle_assembly = solvers[i].mpm_assembly
        if particle_assembly is not None:
            particles = worlds[i].model.mpm
            assert particles is not None and particles is particle_assembly.mpm
            particle_assemblies.append(particle_assembly)
            embeddings.append(particles.embedding_state)
    with binding_change(sim, *embeddings):
        for state, assembly in zip(embeddings, particle_assemblies, strict=True):
            state.positions = assembly.surface_positions
            validate_layout(state, Lifetime.WORLD)
        # Peers retain the assembled material version even after input edits.
        sim.assembled_revisions = tuple(
            w.material_revision
            if not w.has_solid
            else batches[i].local_data.material_revisions[0]
            for i, w in enumerate(worlds)
        )
        sim.invalidate_capture()
        sim.execution = execution
        sim.runtime_batches = batches
        from enjade.api.domain_bindings import bind_world

        for i in indices:
            bind_world(sim, i)
    _retain_rigid_geometry(sim.rigid_geometry_cache, batches)
    if index is not None:
        execution.batch_status[index].zero_()
        execution.counters[index].zero_()
    return sim
