# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Bind contact, material and body dependencies once per solver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from enjade.backend import runtime as gpu
from enjade.core.layout.data import TransitionPhase

if TYPE_CHECKING:
    from enjade.core.capabilities import ContactStages, RigidStages
    from enjade.execution.dual_state_step import DualStateSolve
    from enjade.solver.assembly.bsr.step import AssemblyAlgo

Stages = tuple[Callable[[], object], ...]


def _run(stages: Stages) -> None:
    for call in stages:
        call()


def _parallel(left: Stages, right: Stages) -> Stages:
    if not left or not right:
        return left + right
    return (partial(gpu.independent, partial(_run, left), partial(_run, right)),)


def _contacts(
    solver: DualStateSolve, first: int, overlap: bool
) -> tuple[Stages, Stages]:
    contact = solver.contact
    geometry: Stages
    publish: Stages
    if solver.dat.empty_refresh is not None and not contact.mesh_contacts:
        geometry, publish = (solver.dat.empty_refresh,), ()
    else:
        geometry = contact.geometry_calls[first]
        publish = contact.publication_calls[first]
    if not overlap:
        geometry += publish
        publish = ()
    geometry += solver.states[TransitionPhase.TRIAL_BIND]
    if contact.mesh_contacts:
        publish += solver.assembly.refresh
    if contact.area_enabled:
        publish += (contact.area_call,)
    return geometry, publish


def _responses(contact: ContactStages, first: int) -> None:
    _run(contact.response_calls[first])


def _matrix(
    assembly: AssemblyAlgo,
    parallel_body: RigidStages | None,
    responses: Stages,
    *,
    stable: bool = False,
) -> Stages:
    if assembly.data.is_mpm:
        from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

        if not isinstance(assembly, MPMAssemblyAlgo):
            raise TypeError("Expected MPM assembly")
        # Grid support and numeric rows consume the response corner masks.
        # Complete the response before scanning the compact contact graph.
        grid = assembly.solid_grid
        rows: Stages = (
            ()
            if grid.grid_only
            else (assembly.call_numeric, assembly.call_grid_contact)
        )
        planes: Stages = (
            (assembly.call_plane_blocks,)
            if assembly.call_plane_blocks is not None
            else ()
        )
        return responses + grid.pattern + rows + planes + grid.pressure_calls
    # Prefix uses contact counts. References need the response corner masks.
    prefix = () if stable else (assembly.call_prefix,)
    references = (
        (assembly.call_columns, assembly.call_references)
        if assembly.dynamic_pattern and not stable
        else ()
    )
    pending: Stages
    stages: Stages = ()
    if responses:
        stages = _parallel(prefix, responses)
        prefix = ()
    if parallel_body is None:
        stages += prefix
        pending = references
    else:
        stages += _parallel((parallel_body.assemble_contact,), prefix + references)
        pending = (parallel_body.reduce,)
    material = (assembly.call_material,) if assembly.data.tasks else ()
    stages += _parallel(pending, material)

    # Soft and rigid kernels own disjoint rows. Publish after both writers.
    soft: Stages = ()
    rigid: Stages = ()
    if assembly.data.soft:
        soft = (
            partial(
                assembly.call_contact, assembly.analytic_collision, assembly.initial_dt
            ),
        )
    if assembly.data.bodies:
        rigid = (partial(assembly.call_body, assembly.analytic_collision),)
    return stages + _parallel(soft, rigid) + (assembly.call_publish,)


def _prepare(
    solver: DualStateSolve,
    contacts: tuple[Stages, Stages],
    parallel_body: RigidStages | None,
    overlap: bool,
    *,
    reset_diagnostic: bool = True,
) -> tuple[Stages, Stages]:
    """Separate refresh work from loads that must run on every refinement."""
    geometry, index = contacts
    initialize: Stages = (solver.pcg.initialize,)
    if not reset_diagnostic:
        pcg = solver.pcg
        initialize = (
            ()
            if pcg.residual_forwarding or pcg.history is None
            else (pcg.history.zero_,)
        )
    if parallel_body is not None:
        assert solver.joint is not None
        affine = (solver.joint.prepare, parallel_body.call_bulk)
        geometry = initialize + _parallel(affine, geometry)
        initialize = ()
    elif solver.joint is not None:
        initialize += (solver.joint.prepare,)

    if solver.refinement is not None:
        return geometry + index, initialize + (solver.refinement.bulk,)
    bulk = (solver.assembly.prepare_bulk,)
    if overlap:
        # Publication reads accepted geometry while material reads the trial.
        return geometry + initialize + _parallel(index, bulk), ()
    return geometry, initialize + index + bulk


def _numeric(
    solver: DualStateSolve,
    serial_body: RigidStages | None,
    parallel_body: RigidStages | None,
    overlap: bool,
    *,
    stable: bool = False,
) -> tuple[Stages, ...]:
    """Bind serial body loads once and share the matrix tail across passes."""
    assembly = solver.assembly
    responses = tuple(partial(_responses, solver.contact, first) for first in (0, 1))
    if stable:
        responses = (partial(_run, solver.contact.plane_calls),)
    if overlap and serial_body is None:
        return tuple(
            _matrix(assembly, parallel_body, (response,)) for response in responses
        )

    before: Stages = ()
    after: Stages = ()
    if serial_body is not None:
        if solver.refinement is None:
            before = (serial_body.call_bulk,)
            if solver.mpm_assembly is not None:
                before += (solver.mpm_assembly.compact_body_bulk,)
        after = (serial_body.initialize,)
    after += _matrix(assembly, parallel_body, (), stable=stable)
    return tuple(before + (response,) + after for response in responses)


@dataclass(frozen=True, slots=True)
class AssemblyPlan:
    refresh: tuple[Stages, Stages]
    numeric: tuple[Stages, Stages]
    overlap_bulk: bool
    first_differs: bool
    capture_branches: tuple[gpu.Stream | None, Callable[[int], None], Stages] | None = (
        None
    )

    @classmethod
    def bind(
        cls, solver: DualStateSolve, *, hybrid_dat: bool, joint_dat: bool
    ) -> AssemblyPlan:
        body, contact, data = (
            solver.body_transition,
            solver.contact,
            solver.assembly.data,
        )
        parallel = bool(
            hybrid_dat
            and joint_dat
            and solver.refinement is None
            and solver.joint is not None
            and body is not None
            and body.body_dofs == 12
            and len(body.data.chunks)
            and not data.is_mpm
            and (
                contact.search_pages.world.contact_schedule is not None
                or solver.dat.schedule.parallel
            )
        )
        assert solver.assembly.budget is not None
        overlap = bool(
            contact.mesh_contacts and data.soft and solver.assembly.budget.overlap_bulk
        )
        serial_body, parallel_body = (None, body) if parallel else (body, None)
        regular = _contacts(solver, 0, overlap)
        initial = _contacts(solver, 1, overlap)
        refresh, loads = _prepare(solver, regular, parallel_body, overlap)
        if initial == regular:
            first_refresh, first_loads = refresh, loads
        else:
            first_refresh, first_loads = _prepare(
                solver, initial, parallel_body, overlap
            )
        numeric, first_numeric = _numeric(solver, serial_body, parallel_body, overlap)
        # For a compact pair list the cost of testing the empty path
        # on every sweep exceeds the saved work in a busy batch.
        if (
            not (joint_dat and solver.dat.schedule.flat_pairs)
            and body is not None
            and not data.soft
            and contact.search_pages.world.analytic_refresh
            and (
                not contact.mesh_contacts
                or contact.search_pages.world.contact_cache is not None
            )
        ):
            # Empty history and a certified empty search leave the sparsity
            # pattern unchanged. Plane contacts and all body loads stay live.
            choose = solver.bind_analytic_refresh()
            refresh_free, loads_free = _prepare(
                solver,
                ((), ()),
                parallel_body,
                overlap,
                reset_diagnostic=False,
            )
            (numeric_free,) = _numeric(
                solver, serial_body, parallel_body, overlap, stable=True
            )
            empty = refresh_free + loads_free + numeric_free
            if not contact.mesh_contacts:
                # Static BSR columns are built at bind time. Share the same
                # empty assembly without any device-side branch or BVH.
                fixed: Stages = (choose, *empty)
                return cls(
                    refresh=(fixed, fixed),
                    numeric=((), ()),
                    overlap_bulk=overlap,
                    first_differs=False,
                )

            stream = gpu.conditional_stream()
            calls = (
                partial(_run, empty),
                partial(_run, refresh + loads + numeric),
                partial(_run, first_refresh + first_loads + first_numeric),
            )

            def dispatch(first: int) -> None:
                if gpu.is_current_stream_capturing():
                    gpu.graph_switch(stream, choose.with_handle, calls)
                else:
                    calls[1 + first]()

            return cls(
                refresh=((partial(dispatch, 0),), (partial(dispatch, 1),)),
                numeric=((), ()),
                overlap_bulk=overlap,
                first_differs=False,
                capture_branches=(stream, choose.with_handle, calls),
            )
        return cls(
            refresh=(refresh, first_refresh),
            numeric=(loads + numeric, first_loads + first_numeric),
            overlap_bulk=overlap,
            first_differs=regular != initial,
        )
