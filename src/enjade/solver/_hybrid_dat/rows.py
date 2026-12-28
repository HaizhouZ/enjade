import numpy as np


def joint_rotation(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z]])


def joint_tables(meta):
    from enjade.model.joint_dat import JOINT_ROWS

    descriptors, frames, columns = [], [], []
    for joint in meta['joints']:
        parent, child = joint['parent'], joint['child']
        slide = joint['kind'] == 'prismatic'
        scalar, spatial = JOINT_ROWS[joint['kind']]
        descriptors.append([parent, child, int(slide), len(columns), scalar, spatial])
        # The world parent has no columns. Its coefficients are zero; using
        # the child as a valid placeholder lets owner packing merge both sides.
        parent_owner = child if parent < 0 else parent
        cols = np.r_[7*parent_owner+np.arange(7), 7*child+np.arange(7)]
        columns.extend([cols] * spatial)
        for side in ('parent', 'child'):
            axes = joint_rotation(joint[side+'_quaternion'])
            frames.extend([*joint[side+'_position'], *axes.T.ravel()])
    indices = np.asarray(columns)
    return descriptors, frames, indices
