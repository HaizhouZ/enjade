"""Static support of the mesh-contact operator, separate from force activation."""


def has_mesh_contact_pairs(model):
    """Conservative proof: soft vertices or any unfiltered body pair need search."""
    if model.soft_vertex_count:
        return True
    excluded = {
        tuple(sorted((joint.parent, joint.child)))
        for joint in model.joints
        if joint.parent >= 0 and not joint.collide_connected
    }
    return any(
        (a, b) not in excluded
        for a in range(len(model.bodies))
        for b in range(a + 1, len(model.bodies))
    )
