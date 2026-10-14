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
    degrees: Any


@dataclass(frozen=True)
class ContactModel:
    integers: Any
    scalars: Any
    settings: Any
    layout: tuple
    prior: Any = None
    response: Any = None


@dataclass(frozen=True)
class PlaneContacts:
    state: Any
    active: Any
    depth: Any
    table: Any
    count: int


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
