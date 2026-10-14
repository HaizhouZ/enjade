"""Compile-time names for the preserved packed ABI; no runtime indirection added."""


class Field:
    vertex_count = 0
    color_count = 1
    candidate_count = 2
    contact_count = 3
    particle_flags = 4
    particle_colors = 5
    color_offsets = 6
    color_ids = 7
    tri_indices = 8
    tet_indices = 9
    edge_indices = 10
    tri_offsets = 11
    tri_inc = 12
    tet_offsets = 13
    tet_inc = 14
    edge_offsets = 15
    edge_inc = 16
    contact_ids = 17
    contact_offsets = 18
    contact_inc = 19
    dat_candidates = 20
    update_offsets = 21
    update_ids = 22
    dat_vertices = 23
    dat_vertex_count = 24
    dat_mask = 25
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
    contact_weights = 44
    contact_normals = 45
    contact_params = 46
    contact_slip_offset = 47
    dt = 48
    dat_eps = 49
    dat_gamma = 50
    prior_tri_metric = 51
    prior_edge_angle = 52
    prior_tet_state = 53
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


class ShapeField:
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
