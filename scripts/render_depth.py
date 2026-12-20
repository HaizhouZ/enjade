"""Small orthographic depth-buffer renderer for near-coplanar cloth and boxes."""

import numpy as np
from PIL import Image


def fixed_camera(center, span, eye):
    """Bind a view once for the complete trajectory."""
    eye = eye / np.linalg.norm(eye)
    right = np.cross([0., 0., 1.], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)

    def project(points, unused_center, unused_span, w, h, zoom):
        local = points - center
        return np.c_[
            w / 2 + local @ right * h / span, h / 2 - local @ up * h / span
        ], local @ eye

    return project


def rasterize_triangle(pixels, zbuffer, screen, depth, color, edge_color, edge_width):
    """Depth-test one projected triangle and draw its visible edges."""
    height, width = zbuffer.shape
    lo = np.maximum(np.floor(screen.min(0)).astype(int), [0, 0])
    hi = np.minimum(np.ceil(screen.max(0)).astype(int), [width - 1, height - 1])
    if np.any(hi < lo):
        return
    yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    a, b, c = screen
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-10:
        return
    wa = (
        (b[1] - c[1]) * (xx + 0.5 - c[0]) + (c[0] - b[0]) * (yy + 0.5 - c[1])
    ) / den
    wb = (
        (c[1] - a[1]) * (xx + 0.5 - c[0]) + (a[0] - c[0]) * (yy + 0.5 - c[1])
    ) / den
    wc = 1 - wa - wb
    zz = wa * depth[0] + wb * depth[1] + wc * depth[2]
    old = zbuffer[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    mask = (wa >= 0) & (wb >= 0) & (wc >= 0) & (zz > old)
    old[mask] = zz[mask]
    patch = pixels[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    patch[mask] = color
    distance = np.minimum(
        np.minimum(
            wa * abs(den) / max(np.linalg.norm(b - c), 1e-10),
            wb * abs(den) / max(np.linalg.norm(c - a), 1e-10),
        ),
        wc * abs(den) / max(np.linalg.norm(a - b), 1e-10),
    )
    patch[mask & (distance < edge_width)] = edge_color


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
