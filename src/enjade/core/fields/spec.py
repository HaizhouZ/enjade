"""Compile-time names for the preserved packed ABI; no runtime indirection added."""

from kCuteDSL.contracts import ContractBase

# Membrane, bending, transverse shear and angular inertia,
# and compatibility of the APIC and contact interpolants.
SHELL_ROWS = 3 + 3 + 3 + 3 + 3

# Maximum number of independently scheduled trial contact tiles.
TRIAL_CONTACT_TILES = 128


class Field(ContractBase):
    vertex_count = 0
    rigid_dat_disabled = 1
    candidate_count = 2
    contact_count = 3
    particle_flags = 4
    contact_normal_form = 5
    preserve_contact_force = 6
    freeze_friction_recovery = 7
    tri_indices = 8
    tet_indices = 9
    edge_indices = 10
    tri_offsets = 11
    tri_inc = 12
    section_start = 13
    section_end = 14
    section_width = 15
    contact_offsets = 18
    contact_inc = 19
    dat_candidates = 20
    dat_vertex_count = 24
    surface_tri_indices = 26
    surface_edge_indices = 27
    vertex_body = 28
    body_count = 29
    soft_vertex_count = 30
    body_collision_filter = 31
    particle_mass = 32
    old_q = 33
    inertia = 34
    reference = 35
    tri_poses = 36
    tri_materials = 37
    tri_areas = 38
    tet_poses = 39
    tet_materials = 40
    edge_bending_properties = 41
    edge_rest_angle = 42
    edge_rest_length = 43
    collision_thickness = 44
    body_soft_contact_width = 45
    mesh_width = 46
    plane_width = 47
    dt = 48
    dat_eps = 49
    dat_gamma = 50
    prior_tri_metric = 51
    prior_edge_angle = 52
    dat_bound_push = 53
    length_scale = 54
    contact_area = 55
    contact_component = 56
    contact_area_enabled = 57

    collision_vertex_mask = 58
    dat_group = 59
    collision_vertices = 60
    collision_vertex_count = 61
    shape_geometry = 62
    vertex_shape = 63

    contact_features = 64


class ShapeField(ContractBase):
    shape_stride: int = 4
    data_stride: int = 15
    count = 0
    vertices = 1
    triangles = 2
    shapes = 3
    proxies = 4
    data = 5
    points = 6
    radii = 7
    contacts = 8
    ranges = 9
    faces = 10
    corners = 11
    polygon_points = 12
    normals = 13
    face_count = 14
    corner_count = 15
    polygon_count = 16
    plane_map = 17
    size = 18


class BodyPhaseId(ContractBase):
    BEGIN = 0
    TRIAL = 1
    MOTION = 2
    ANCHOR = 3
    COMMIT = 4


class TransitionPhaseId(ContractBase):
    TRIAL = BodyPhaseId.TRIAL
    TRIAL_BIND = 5
    ANCHOR_BIND = BodyPhaseId.MOTION
    ANCHOR_ACCEPT = BodyPhaseId.ANCHOR
    COMMIT = BodyPhaseId.COMMIT


class SurfacePhaseId(ContractBase):
    TRIAL = 0
    ANCHOR = 1
    CURVE = 2
