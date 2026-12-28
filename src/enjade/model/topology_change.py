"""Material edits are planned against the accepted world and published here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from weakref import ref

import numpy as np

from enjade.common.runtime import host_array
from enjade.model.mesh import tensor

if TYPE_CHECKING:
    from enjade.common.runtime import Tensor
    from enjade.model.mpm_ligament import Ligament
    from enjade.model.scene import Model


@dataclass(frozen=True)
class VertexTransfer:
    """One replaced interval within a material. Source IDs are old world IDs.

    A missing source denotes stable particle IDs. In that case changed is a
    particle mask. Otherwise changed holds local indices in the new interval.
    Unspecified channels keep the values supplied by the new model.
    """

    source: np.ndarray | None
    changed: np.ndarray
    position_data: np.ndarray | None = None
    velocity: np.ndarray | Tensor | None = None
    target: np.ndarray | None = None
    force: np.ndarray | Tensor | None = None
    first: int = 0


@dataclass(frozen=True)
class TopologyChange:
    """A material edit with its replacement and contact ancestry.

    The replacement is an FEM model, an MPM material with its contact skin,
    or rod strands with their nodal loads, respectively.
    """

    material: Literal["fem", "mpm", "rod"]
    result: object
    vertices: VertexTransfer | None
    replacement: Model | tuple
    gap: float
    offset: np.ndarray | None


@dataclass(frozen=True)
class FieldUpdate:
    """A label or ligament update that does not change the packed layout."""

    material = "mpm"
    result: object
    count: int
    labels: Tensor | None = None
    links: Ligament | None = None

    def commit(self, sim, index):
        m = sim.worlds[index].model.mpm
        if self.labels is not None:
            m.labels.copy_(self.labels)
            if m.fracture is not None:
                from enjade.solver.mpm_grid import publish_fields
                publish_fields(m, self.count)
                sim._episode_reset = None
        else:
            grid = sim._solvers[index].assembly.solid_grid
            try:
                grid.update_ligament(self.links, len(m.x))
            except Exception:
                grid.update_ligament(m.ligament, len(m.x))
                raise
            m.ligament = self.links
        m.fragment_count = self.count


def _carry_particles(world):
    """Rebind the unedited particle material after a rod or FEM topology change."""
    m = world.model.mpm
    m.check()
    new = m._copy_material(m.x, m.v)
    new.fracture = m.fracture
    if not m.skin_count:
        return (new, None, None), ()
    from enjade.model.mpm_skin import refine_skin, skin_mesh

    points, faces, labels = skin_mesh(world.model)
    splits = []
    points, faces, labels = refine_skin(
        points, faces, labels, m.settings.spacing, splits
    )
    if splits and labels is not None:
        new.skin_labels = tensor(labels, "int32")
    return (new, points, faces), splits


def _assemble(old, rod, change):
    """Select each material once, independent of the owner of the CUDA graph."""
    splits = ()
    particles = None
    if change.material == "mpm":
        particles = change.replacement
    elif old is not None and old.model.mpm is not None:
        particles, splits = _carry_particles(old)

    if change.material == "fem":
        mesh = change.replacement
    elif rod is not None:
        mesh = old.model.fem_source if old is not None else None
        if mesh is not None and old.model.plasticity is not None:
            mesh = mesh.clone()
            old._carry_reference(mesh)
    else:
        mesh = old.model._without_mpm()
        old._carry_reference(mesh)
    return mesh, particles, splits


def _prepare_rod(rod, old, change, mesh, particles):
    from enjade.solver.rod import CudaRod

    options = dict(rod._options, mesh=mesh, mpm_skin=particles)
    edited = change.material == "rod"
    strands, forces, torques = (
        change.replacement if edited else (rod.rods, rod.forces, rod.torques)
    )
    if isinstance(rod, CudaRod):
        options["_defer"] = True
    candidate = type(rod)(strands, rod.dt, _tube_source=None if edited else old, **options)
    return candidate, forces, torques


def _pack_world(old, change, mesh, particles):
    """Attach the rigid tail before prepending the grid and contact samples."""
    model = old.model
    edited = change.material == "fem"
    if edited:
        if model.bodies:
            mesh = mesh.with_bodies(model.bodies, joints=model.joints)
            mesh.data.excluded_body_pairs = model.data.excluded_body_pairs
            mesh._body_aliases = model._body_aliases.copy()
        if model.data.collision_vertex_mask is not None:
            mask = host_array(model.data.collision_vertex_mask)
            mesh.data.collision_vertex_mask = tensor(
                np.r_[
                    change.result.interpolate(mask) > 0, mask[model.soft_vertex_count :]
                ],
                "int32",
            )
    if particles is not None:
        mesh.add_mpm(*particles)
    if not edited or model.bodies:
        return mesh, None, None
    velocity = change.vertices.velocity
    if particles is not None:
        velocity = np.vstack((np.zeros((mesh.material_slice("mpm").stop, 3)), velocity))
    return mesh, mesh.rest, velocity


def commit(
    sim,
    index,
    change: TopologyChange | FieldUpdate,
    *,
    rod=None,
    strand=0,
    dependent=None,
    recapture=True,
):
    """Stage all dependent state before exposing the new binding or event."""
    from enjade.contact.remap import restore_edit

    if isinstance(change, FieldUpdate):
        # No vertex, graph or interface changes. Keep captured addresses.
        change.commit(sim, index)
        return change.result

    old = sim.worlds[index] if sim is not None else None
    mesh, particles, splits = _assemble(old, rod, change)
    managed = old is not None and old.model.assets is not None
    staged = []
    candidate = None
    if rod is not None:
        candidate, forces, torques = _prepare_rod(rod, old, change, mesh, particles)

    damage = []

    def migrate(current):
        if candidate is not None:
            if sim is not None:
                if managed:
                    from enjade.solver._schedule.materials import bind_rod
                    bind_rod(sim, index, candidate)
                else:
                    candidate._bind(sim)
            candidate.set_load(forces=forces, torques=torques, gravity=rod.gravity)
            (candidate if managed else candidate.state).frames = rod.frames
            candidate._check_bindings()
        if current is not None:
            current.frames = old.frames
            restore_edit(old, current, change, splits)
            if change.gap and change.vertices is not None:
                span = current.model.material_slice(change.material)
                sim._open_vertices(index, span.start + change.vertices.first, change.offset, change.gap)
            for (i, _), state in sim._damage.items():
                if i == index:
                    damage.append((state, state.transfer(current, change, strand)))
            if old.bonds is not None:
                current.bonds = old.bonds._stage_topology(current)
                staged.append(("bonds", old.bonds, current.bonds))
            if old.flow is not None:
                from enjade.solver._schedule.materials import bind_checkpoint

                current.flow = old.flow._stage_topology(current)
                bind_checkpoint(sim, index, current.flow)
                staged.append(("flow", old.flow, current.flow))
        if dependent is not None:
            staged.append((None, dependent, dependent._stage_topology(candidate or sim)))

    if sim is None:
        # A free strand has no contact world or solver storage.
        migrate(None)
    else:
        packed = ((candidate._model, None, None) if candidate is not None
                  else _pack_world(old, change, mesh, particles))
        model = packed[0]
        if old is not None and managed:
            model.assets = old.model.assets
            model.sample_ranges = old.model.sample_ranges
            model.bonded, model.fluid = old.model.bonded, old.model.fluid
            if candidate is not None:
                model.strands = candidate.rods
                names = list(old.model.strand_names)
                if change.material == "rod":
                    names.insert(strand, names[strand])
                model.strand_names = tuple(names)
        sim.replace_world(index, *packed, _migrate=migrate, _recapture=recapture)

    if candidate is not None:
        if sim is None:
            candidate.graph._owner = ref(rod)
        vars(rod).update(vars(candidate))
        if sim is not None:
            sim.worlds[index].rod = rod if managed else rod.state
    for state, fresh in damage:
        vars(state).update(vars(fresh))
    for field, dependent, replacement in staged:
        if candidate is not None and getattr(replacement, "rod", None) is candidate:
            replacement.rod = rod
        vars(dependent).update(vars(replacement))
        if field is not None:
            setattr(sim.worlds[index], field, dependent)
    return change.result
