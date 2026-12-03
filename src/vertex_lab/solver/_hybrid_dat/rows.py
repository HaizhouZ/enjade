import ctypes as C

import numpy as np

from .simplex import P, kernel, pointers


def joint_rotation(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z]])


def joint_tables(meta):
    descriptors, frames, columns = [], [], []
    for joint in meta['joints']:
        parent, child = joint['parent'], joint['child']
        slide = joint['kind'] == 'prismatic'
        descriptors.append([parent, child, int(slide), len(columns)])
        # The world parent has no columns. Its coefficients are zero; using
        # the child as a valid placeholder lets owner packing merge both sides.
        parent_owner = child if parent < 0 else parent
        cols = np.r_[7*parent_owner+np.arange(7), 7*child+np.arange(7)]
        columns.extend([cols] * (42 if slide else 12))
        for side in ('parent', 'child'):
            axes = joint_rotation(joint[side+'_quaternion'])
            frames.extend([*joint[side+'_position'], *axes.T.ravel()])
    indices = np.asarray(columns)
    return descriptors, frames, indices


class SourceRows(C.Structure):
    _fields_ = [(name,C.c_void_p) for name in ('box','owner','joint_cols','mesh_ids','mesh_count','pairs','points','modes',
                     'joint_values','joint_bounds','caps','anchor','trial','geometry','coeff','soft','xyz','thickness','plane_mask','status')]
    _fields_ += [(name,C.c_int) for name in ('boxes','joints','capacity','ns','stride')] + [('gamma',C.c_double),('allowance',C.c_float),('push',C.c_float)]


def bind_prepared_selection(library, source, plane, fixed, bodies, rigid_points, caps, packed,
                            cache, chords, live, capacity, masks, prefix, scan, ids):
    inputs = [source,*pointers(plane,fixed),bodies,rigid_points,*pointers(caps,packed,cache)]
    types = [SourceRows,P,P,C.c_int,C.c_int,P,P,P]
    if hasattr(library,"spatial_prepare_chords"):
        name = "spatial_prepare_chords"
        chord_ptr = chords.data_ptr()
        inputs.append(chord_ptr)
        types.append(P)
    else:
        name = "spatial_prepare_geometry"
        chord_ptr = cache.data_ptr()+96*rigid_points
    prepare = kernel(library,name,types,inputs)
    select = kernel(library,"spatial_select_prepared",[SourceRows,P,P,C.c_int,P,P,P,P],
                    [source,chord_ptr,live,capacity,*pointers(masks,prefix,scan,ids)])
    return prepare,select


def host_columns(storage, rows, owner_columns):
    if not owner_columns:
        return storage[:14*rows].numpy().reshape(14, rows)
    bases = storage[:2*rows].numpy().reshape(rows, 2).T
    slots = np.arange(14, dtype=np.int32)
    return bases[slots // 7] + slots[:, None] % 7
