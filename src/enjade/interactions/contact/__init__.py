"""Solid contact models and their shared response and DAT routes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enjade.core.capabilities import ContactSelectionGeometry
from enjade.core.geometry.contact import ContactModel as ContactModel


def contact_models(
    model: ContactSelectionGeometry, search: bool
) -> frozenset[ContactModel]:
    """Resolve once per World geometry, before solver and graph binding."""
    models: set[ContactModel] = set()
    if not model.has_solid:
        return frozenset()
    triangles, edges = model.collision_surfaces()
    # An analytic proxy occupies one triangle slot in the VT search tree.
    # Only native faces contribute a VT row. Analytic pressure uses local quadrature.
    proxies = sum(len(body.collision_shapes) for body in model.bodies)
    faces = len(triangles) > proxies
    if search:
        if faces:
            models.add(ContactModel.VT)
        if len(edges):
            models.add(ContactModel.EE)
        if proxies:
            models.add(ContactModel.ANALYTIC)
    if len(model.planes) and len(model.rest):
        models.add(ContactModel.PLANE)
    m = model.mpm
    if m is not None:
        if model.mpm_point_pairs:
            models.add(ContactModel.PP)
        if len(model.planes) or (search and (faces or proxies)):
            models.add(ContactModel.MPM_POINT)
        if ContactModel.PP in models or (
            m.implicit_boundary and search and (faces or proxies)
        ):
            models.add(ContactModel.MPM_IMPLICIT)
    return frozenset(models)
