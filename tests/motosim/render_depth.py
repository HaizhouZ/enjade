"""Small orthographic depth-buffer renderer for near-coplanar cloth and boxes."""

import numpy as np
from PIL import Image


def render(case, frame, project, colors, width=600, height=580):
    q = case["q"][min(frame, len(case["q"]) - 1)]
    tri = case["tri"]
    xy, depth = project(q, None, None, width, height, True)
    image = np.full((height, width, 3), [237, 241, 244], dtype=np.uint8)
    zbuffer = np.full((height, width), -np.inf)
    vertices = q[tri]
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    intensity = 0.52 + 0.48 * np.abs(normals @ np.array([0.3, -0.5, 0.8124]))
    rgb = (colors[case["group"][tri[:, 0]]] * intensity[:, None]).astype(np.uint8)
    for face, color in zip(tri, rgb):
        p = xy[face]
        xmin, ymin = np.maximum(np.floor(p.min(0)).astype(int), [0, 0])
        xmax, ymax = np.minimum(np.ceil(p.max(0)).astype(int), [width - 1, height - 1])
        if xmax < xmin or ymax < ymin:
            continue
        determinant = np.cross(p[1] - p[0], p[2] - p[0]).item()
        if abs(determinant) < 1e-12:
            continue
        y, x = np.mgrid[ymin : ymax + 1, xmin : xmax + 1]
        dx, dy = x + 0.5 - p[0, 0], y + 0.5 - p[0, 1]
        u = (dx * (p[2, 1] - p[0, 1]) - dy * (p[2, 0] - p[0, 0])) / determinant
        v = ((p[1, 0] - p[0, 0]) * dy - (p[1, 1] - p[0, 1]) * dx) / determinant
        z = depth[face[0]] * (1 - u - v) + depth[face[1]] * u + depth[face[2]] * v
        old = zbuffer[ymin : ymax + 1, xmin : xmax + 1]
        mask = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > old)
        image[ymin : ymax + 1, xmin : xmax + 1][mask] = color
        old[mask] = z[mask]
    return Image.fromarray(image)
