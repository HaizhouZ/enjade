# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Event-time collision feature maps for accepted world replacements."""

import ctypes as ct
import numpy as np

from enjade.aot.dispatch import cuda_entry, native_fields, native_pointers
from enjade.aot.library import load_runtime
from enjade.common import prepare, runtime as gpu


class _ContactSlots(ct.Structure):
    _fields_ = native_fields(
        (ct.c_void_p, "keys ids weights data state previous control corner_masks area"),
    )

    @classmethod
    def bind(cls, world):
        history = world.contact_history
        area = (
            world.contact_slot_area_weight
            if world.model.contact.reference_area > 0
            else None
        )
        return cls(
            *(getattr(history, name).data_ptr() for name, _ in cls._fields_[:-1]),
            area.data_ptr() if area is not None else None,
        )


class _ContactRemap(ct.Structure):
    _fields_ = native_fields(
        (_ContactSlots, "src dst"),
        (ct.c_void_p, "rows free_count moved features prefix"),
        (ct.c_int, "cap capacity width start stop shift shape"),
    )


def _matching_rows(old, new, offset):
    """Unique oriented face or ordered edge matches, excluding removed IDs."""
    result = np.full(len(old), -1, np.int32)
    if not len(old) or not len(new):
        return result
    valid = np.flatnonzero(np.all(old >= 0, axis=1))
    rows = np.concatenate((old[valid], new), axis=0)
    _, labels = np.unique(rows, axis=0, return_inverse=True)
    left, right = np.split(labels.ravel(), [len(valid)])
    counts = np.bincount(right, minlength=labels.max() + 1)
    source_counts = np.bincount(left, minlength=len(counts))
    match = (counts[left] == 1) & (source_counts[left] == 1)
    lookup = np.full(len(counts), -1, np.int32)
    lookup[right] = offset + np.arange(len(new))
    result[valid[match]] = lookup[left[match]]
    return result


def _feature_map(old, new, source):
    # The collision index space is vertices, edges, faces, analytic shapes.
    # Insertions and duplicated crack lips do not have a unique predecessor.
    valid = np.flatnonzero(source >= 0)
    counts = np.bincount(source[valid], minlength=old.n)
    valid = valid[counts[source[valid]] == 1]
    vertices = np.full(old.n, -1, np.int32)
    vertices[source[valid]] = valid
    faces, edges = old.model.collision_geometry
    dest_faces, dest_edges = new.model.collision_geometry
    edges = np.sort(vertices[gpu.host_array(edges)[:, 2:]], axis=1)
    dest_edges = np.sort(gpu.host_array(dest_edges)[:, 2:], axis=1)
    faces = vertices[gpu.host_array(faces)]
    dest_faces = gpu.host_array(dest_faces)
    features = np.concatenate(
        (
            vertices,
            _matching_rows(edges, dest_edges, new.n),
            _matching_rows(faces, dest_faces, new.n + len(dest_edges)),
        )
    )
    shift = new.n + len(dest_edges) + len(dest_faces) - len(features)
    return gpu.tensor(features), shift


def restore_contacts(old, new, *, source=None, moved=None):
    """Copy surviving rows and leave hash, incidence and epoch scratch fresh.

    A particle split only changes the solver prefix. A remeshed FEM world
    supplies explicit old vertex identities for unique, stationary vertices.
    Both paths preserve the original carrier as well as the reduced key.
    """
    src, dst = old.contact_history, new.contact_history
    if src is None or dst is None:
        return
    mapping = mask = None
    start = stop = shape = 0
    if moved is not None or source is not None:
        count = int(src.control[1].item())
        if count == 0:
            return
    if source is not None:
        mapping, shift = _feature_map(old, new, source)
        shape = len(mapping)
    else:
        m = old.model.mpm
        start, stop = m.nodes, m.fem_offset
        shift = new.model.mpm.nodes - start
        if new.n - old.n != shift or old.cap != new.cap:
            raise ValueError("Field replacement changed the collision layout")
        if moved is not None:
            mask = gpu.tensor(moved, dtype=gpu.int32)
    args = _ContactRemap(
        _ContactSlots.bind(old),
        _ContactSlots.bind(new),
        *native_pointers(dst.rows, dst.free_count, mask, mapping, None),
        old.cap,
        new.cap,
        src.data.shape[0],
        start,
        stop,
        shift,
        shape,
    )
    call = cuda_entry(load_runtime()[0].vertex_remap_contacts,
                      ct.POINTER(_ContactRemap), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p)
    grid = new.response_grid
    if grid is None:
        budget = new.mesh_budget
        grid = budget.response_grid(budget.contact_grid(new))

    def launch(mark):
        call(
            ct.byref(args),
            ct.sizeof(args),
            grid,
            mark,
            gpu.current_stream().cuda_stream,
        )

    if moved is not None or source is not None:
        prefix = gpu.empty(count, dtype=gpu.int32)
        args.prefix = prefix.data_ptr()
        launch(True)
        prepare.scan(prefix, inplace=True)
        if count > new.cap and int(prefix[count - 1].item()) > new.cap:
            raise ValueError("Surviving contacts exceed new capacity")
    launch(False)


def _remap_bodies(old, new):
    """Rigid ids and joint order survive a remesh of the deformable block."""
    for key in (
        "body_pose",
        "body_velocity",
        "body_target",
        "body_force",
        "body_anchor",
        "body_trial",
        "body_rotation_rate",
        "joint_control",
        "joint_multiplier",
        "joint_state",
        "joint_error",
    ):
        source = getattr(old, key, None)
        if source is not None:
            getattr(new, key).copy_(source)
    new._body_goals = {k: v.copy() for k, v in old._body_goals.items()}


def _remap_planes(old, new, source):
    """Retain history only for uniquely matched material points.

    An inserted or duplicated lip has no valid prior force. The next
    detection rebuilds its contacts and any mesh feature pairs.
    """
    ph = old.plane_history
    dst = new.plane_history
    if ph is None or dst is None or not len(old.model.planes):
        return
    source = np.asarray(source, dtype=int)
    valid = source >= 0
    live = source[valid]
    counts = np.bincount(live, minlength=old.n)
    valid[valid] = counts[live] == 1
    for name in ("active", "state", "depth"):
        before = getattr(ph, name).numpy()
        after = getattr(dst, name)
        result = np.zeros(after.shape, dtype=before.dtype)
        result[:, valid] = before[:, source[valid]]
        after.copy_(gpu.tensor(result))
    dst.previous_normals.copy_(ph.previous_normals)

def copy_material_block(old, new, start, dest, count):
    """Copy a contiguous unchanged block of accepted vertices and input commands."""
    if count:
        for key in ("position_data", "velocity", "target", "force"):
            getattr(new, key)[dest : dest + count].copy_(
                getattr(old, key)[start : start + count]
            )


def restore_samples(old, new, splits):
    """Preserve accepted sample state and prolong inputs along refined edges."""
    before, after = old.model.mpm, new.model.mpm
    if after.surface != before.surface + sum(map(len, splits)):
        raise RuntimeError("Missing MPM surface ancestry")
    copy_material_block(old, new, before.nodes, after.nodes, before.surface)
    if splits:
        from enjade.model.mpm_skin import prolong

        # New points start at the edge midpoints in the new rest mesh.
        # They inherit the target and velocity, never a second point load.
        for key in ("target", "velocity"):
            values = getattr(old, key)[before.nodes : before.fem_offset].numpy()
            getattr(new, key)[after.nodes + before.surface : after.fem_offset].copy_(
                prolong(values, splits)[before.surface :]
            )


def restore_coupling(old, new, *, source=None, changed=None):
    """Restore rigid state, plane history and surviving VT/EE contacts.

    A material mesh provides an explicit new-to-old vertex map. Rebuilt
    facets lose their mesh contacts, but unambiguous node IDs still own
    their support history. For particle fields only the prefix shifts;
    changed is then a mask over moved particles, not grid rows.
    """
    if old.model.bodies:
        _remap_bodies(old, new)
    if source is not None:
        _remap_planes(old, new, source)
        if changed is not None:
            source[changed] = -1
        restore_contacts(old, new, source=source)
        return

    before, after = old.model.mpm, new.model.mpm
    if before.fem_count or old.model.bodies:
        restore_contacts(old, new, moved=changed)
    if len(old.model.planes):
        source = np.full(new.n, -1, int)
        source[after.nodes :] = np.arange(before.nodes, old.n)
        if changed is not None:
            source[after.nodes : after.fem_offset][changed] = -1
        _remap_planes(old, new, source)


def restore_edit(old, new, change, splits):
    """Transfer one edited span and map all surviving contact features once."""
    before = old.model.material_slice(change.material)
    after = new.model.material_slice(change.material)
    edit = change.vertices
    # Particle IDs never change when only their fields or positions change.
    # Keep the compact device remap instead of building a host vertex map.
    implicit = edit is None or edit.source is None
    if implicit:
        if (
            change.material != "mpm"
            or before.stop - before.start != after.stop - after.start
        ):
            raise ValueError("Implicit ancestry requires stable particle IDs")
        if edit is not None and edit.changed.shape != (after.stop - after.start,):
            raise ValueError("Expected one displacement flag per particle")
        start = before.start if edit is None else before.stop
        dest = after.start if edit is None else after.stop
        if old.n - start != new.n - dest:
            raise ValueError("Particle edit changed the material tail")
        copy_material_block(old, new, start, dest, old.n - start)
        source = None
        changed = None if edit is None else edit.changed
        span = after
    else:
        # A rod edit can replace just one strand. All other material edits
        # cover the complete material. Neither case copies grid scratch.
        offset = edit.first
        span = slice(after.start + offset, after.start + offset + len(edit.source))
        suffix = after.stop - span.stop
        end = before.stop - suffix
        if (
            offset < 0
            or suffix < 0
            or end < before.start + offset
            or old.n - end != new.n - span.stop
        ):
            raise ValueError("Invalid replacement interval")
        ids = edit.source
        if np.any((ids != -1) & ((ids < before.start + offset) | (ids >= end))):
            raise ValueError("Vertex ancestry leaves the replaced material")
        if np.any((edit.changed < 0) | (edit.changed >= len(ids))):
            raise ValueError("Displaced vertex outside replacement interval")
        source = np.full(new.n, -1, int)
        source[span] = ids
        changed = span.start + edit.changed
        first, dest = before.start, after.start
        if change.material != "mpm":
            first = dest = 0
            if old.model.mpm is not None:
                a, b = old.model.mpm, new.model.mpm
                restore_samples(old, new, splits)
                source[b.nodes : b.nodes + a.surface] = np.arange(a.nodes, a.fem_offset)
                first, dest = a.fem_offset, b.fem_offset
        if before.start - first != after.start - dest:
            raise ValueError("Edit changed an unrelated material")
        for start, out, count in (
            (first, dest, span.start - dest),
            (end, span.stop, old.n - end),
        ):
            source[out : out + count] = np.arange(start, start + count)
            copy_material_block(old, new, start, out, count)

    if edit is not None:
        for key in ("position_data", "velocity", "target", "force"):
            values = getattr(edit, key)
            if values is not None:
                getattr(new, key)[span].copy_(values)
    restore_coupling(old, new, source=source, changed=changed)
