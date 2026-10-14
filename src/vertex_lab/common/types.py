"""Named views used while building TileLang programs; no device-side packing.

Members may be TileLang buffers/expressions or host tensors. Kernel signatures
remain explicit; numerical macros receive only the structures they operate on.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LocalSystem:
    force: Any
    hessian: Any


@dataclass(frozen=True)
class ElementState:
    index: Any
    corner: Any
    positions: Any
    vertices: Any


@dataclass(frozen=True)
class ElasticMaterial:
    # coefficients: mu, lambda, damping, lambda+mu, alpha
    coefficients: Any
    rest_inverse: Any
    previous_metric: Any
    measure: Any
    flags: Any


@dataclass(frozen=True)
class BendingMaterial:
    stiffness: Any
    damping: Any
    rest_length: Any
    rest_angle: Any
    previous_angle: Any
    previous_valid: Any
    flags: Any


@dataclass(frozen=True)
class MaterialTables:
    geometry: Any
    geometry_tail: Any
    coefficients: Any
    coefficient_tail: Any
    geometry_scales: tuple
    material_scales: tuple


@dataclass(frozen=True)
class MaterialHistory:
    membrane: Any
    bending: Any
    tet: Any
    tet_tail: Any


@dataclass(frozen=True)
class WorldState:
    integers: Any
    scalars: Any
    positions: Any
    layout: tuple


@dataclass(frozen=True)
class LocalContacts:
    data: Any
    response: Any
    previous: Any
    weights: Any


@dataclass(frozen=True)
class GeometryState:
    integers: Any
    scalars: Any
    positions: Any
    count: Any
    keys: Any
    settings: Any
    dat_geometry: Any
    pose: Any = None
    motion: Any = None


@dataclass(frozen=True)
class ContactPair:
    kind: Any
    left: Any
    right: Any
    ids: Any
    weights: Any
    normal: Any
    points: Any = None


@dataclass(frozen=True)
class ContactSlots:
    keys: Any
    ids: Any
    weights: Any
    data: Any
    state: Any
    seen: Any
    control: Any
    rows: Any
    births: Any
    mask: Any
    degrees: Any


@dataclass(frozen=True)
class ContactModel:
    integers: Any
    scalars: Any
    settings: Any
    colors: int
    layout: tuple
    prior: Any = None
    response: Any = None


@dataclass(frozen=True)
class LocalBatch:
    integers: Any
    scalars: Any
    positions: Any
    displacement: Any
    layout: tuple


@dataclass(frozen=True)
class PlaneContacts:
    state: Any
    active: Any
    depth: Any
    table: Any
    count: int


@dataclass(frozen=True)
class GenericAccess:
    """One incidence's input location in the generic schedule."""

    records: Any
    positions: Any
    center: Any
    color: Any
    block: Any
    step: Any
    vertex_lane: Any
    world: Any


@dataclass(frozen=True)
class MaterialCatalog:
    geometry: tuple
    geometry_tail: tuple
    coefficients: tuple
    coefficient_tail: tuple


@dataclass(frozen=True)
class DatAcceptance:
    proposal: Any = None
    curve: Any = None
    coefficients: Any = None
    previous: Any = None
    next: Any = None
    active: Any = None
    count: Any = None
    status: Any = None


@dataclass(frozen=True)
class SearchCache:
    integers: Any = None
    scalars: Any = None
    positions: Any = None
    rest: Any = None
    settings: Any = None
    entries: Any = None
    axes: Any = None
    control: Any = None
    count: Any = None
    groups: Any = None
    group_counts: Any = None


@dataclass(frozen=True)
class BodyStateView:
    mode: Any = None
    committed: Any = None
    prior: Any = None
    trial: Any = None
    anchor: Any = None
    target: Any = None
    velocity: Any = None
    rdot: Any = None
    inertia: Any = None
    motion: Any = None
    factor: Any = None
    gravity: Any = None
    force: Any = None
    params: Any = None


@dataclass(frozen=True)
class RigidContacts:
    ids: Any = None
    weights: Any = None
    data: Any = None
    response: Any = None
    inputs: Any = None
    sources: Any = None


@dataclass(frozen=True)
class MaterialAssembly:
    state: WorldState
    system: LocalSystem
    tables: MaterialTables
    catalog: MaterialCatalog
    history: MaterialHistory
