"""Render saved liquid/bag geometry; right view cuts the bag only for visibility."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def triangles(pixels, zbuffer, vertices, faces, color, project):
    height, width = zbuffer.shape
    for ids in faces:
        face = vertices[ids]
        screen, depth = project(face)
        lo = np.maximum(np.floor(screen.min(0)).astype(int), [0, 0])
        hi = np.minimum(np.ceil(screen.max(0)).astype(int), [width - 1, height - 1])
        if np.any(hi < lo):
            continue
        yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        a, b, c = screen
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-10:
            continue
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
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= max(np.linalg.norm(normal), 1e-20)
        shade = 0.62 + 0.38 * abs(normal @ np.array([0.3, -0.5, 0.8124]))
        patch = pixels[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        patch[mask] = np.uint8(np.array(color) * shade)
        distance = np.minimum(
            np.minimum(
                wa * abs(den) / max(np.linalg.norm(b - c), 1e-10),
                wb * abs(den) / max(np.linalg.norm(c - a), 1e-10),
            ),
            wc * abs(den) / max(np.linalg.norm(a - b), 1e-10),
        )
        patch[mask & (distance < 0.45)] = np.uint8(np.array(color) * shade * 0.8)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = np.load(args.directory / "trajectory.npz")
    meta = json.loads((args.directory / "run.json").read_text())
    report = json.loads((args.directory / "report.json").read_text())
    width, height = 1280, 800
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 21)
    small = ImageFont.truetype(font_path, 17)
    eye = np.array([0.7, -1.3, 0.6])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    center = np.array([0.3, 0.3, 0.34])
    scale = 1420
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "60",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.directory / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for frame, bag in enumerate(data["bag"]):
        image = Image.new("RGB", (width, height), (232, 239, 243))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, width, 94), fill=(20, 34, 47))
        draw.text((22, 12), "Hanging FEM bag + MPM liquid", font=font, fill="white")
        draw.text(
            (22, 48),
            f"{meta['liquid_particles']} particles | {meta['liquid_mass_kg']:.2f} kg | 20 x 5 PCG | dt = 1/240 s",
            font=small,
            fill=(180, 214, 231),
        )
        for panel in range(2):

            def project(x):
                rel = x - center
                return np.c_[
                    320 + 640 * panel + scale * (rel @ right), 420 - scale * (rel @ up)
                ], rel @ eye

            # Suspension lines depict the fixed-rim boundary condition, not simulated ropes.
            rim = bag[data["rim"]]
            hoop = np.r_[rim, rim[:1]]
            xy, _ = project(hoop)
            draw.line(list(map(tuple, xy)), fill=(43, 53, 65), width=5)
            for k in (0, len(rim) // 4, len(rim) // 2, 3 * len(rim) // 4):
                anchor = rim[k].copy()
                anchor[2] = 0.565
                xy, _ = project(np.array([rim[k], anchor]))
                draw.line(list(map(tuple, xy)), fill=(76, 87, 99), width=3)
            xy, _ = project(np.array([[0.15, 0.3, 0.565], [0.45, 0.3, 0.565]]))
            draw.line(list(map(tuple, xy)), fill=(65, 74, 86), width=8)
            pixels = np.array(image)
            zbuffer = np.full((height, width), -np.inf, np.float32)
            faces = data["bag_triangles"]
            if panel:
                midpoint = bag[faces].mean(1)
                faces = faces[((midpoint[:, :2] - [0.3, 0.3]) @ eye[:2]) < 0.002]
            triangles(pixels, zbuffer, bag, faces, (222, 153, 78), project)
            triangles(
                pixels,
                zbuffer,
                data["surface"][frame],
                data["triangles"],
                (37, 150, 206),
                project,
            )
            # Particle markers are depth tested; no alteration of their trajectories.
            xy, depth = project(data["q"][frame])
            # Test marker centers against exact projected triangles. Testing a
            # whole disc at one center depth alone makes dots poke through a
            # sloping opaque shell, even though their centers are inside it.
            screen, face_depth = project(bag[faces].reshape(-1, 3))
            screen = screen.reshape(-1, 3, 2)
            face_depth = face_depth.reshape(-1, 3)
            a, b, c = [screen[:, k] for k in range(3)]
            den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (
                a[:, 1] - c[:, 1]
            )
            good = np.abs(den) > 1e-12
            den = np.where(good, den, 1)[:, None]
            xdiff = xy[None, :, 0] - c[:, None, 0]
            ydiff = xy[None, :, 1] - c[:, None, 1]
            wa = (
                (b[:, 1] - c[:, 1])[:, None] * xdiff
                + (c[:, 0] - b[:, 0])[:, None] * ydiff
            ) / den
            wb = (
                (c[:, 1] - a[:, 1])[:, None] * xdiff
                + (a[:, 0] - c[:, 0])[:, None] * ydiff
            ) / den
            wc = 1 - wa - wb
            covered = good[:, None] & (wa >= 0) & (wb >= 0) & (wc >= 0)
            triangle_z = (
                wa * face_depth[:, 0, None]
                + wb * face_depth[:, 1, None]
                + wc * face_depth[:, 2, None]
            )
            front = np.max(np.where(covered, triangle_z, -np.inf), axis=0)
            for p, z, visible_center in zip(xy, depth, depth > front):
                if not visible_center:
                    continue
                x, y = np.rint(p).astype(int)
                radius = 5
                if (
                    x - radius < 0
                    or y - radius < 0
                    or x + radius >= width
                    or y + radius >= height
                ):
                    continue
                yy, xx = np.mgrid[
                    y - radius : y + radius + 1, x - radius : x + radius + 1
                ]
                old = zbuffer[y - radius : y + radius + 1, x - radius : x + radius + 1]
                visible = ((xx - x) ** 2 + (yy - y) ** 2 <= radius**2) & (z > old)
                pixels[y - radius : y + radius + 1, x - radius : x + radius + 1][
                    visible
                ] = (91, 207, 234)
                old[visible] = z
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            draw.text(
                (22 + 640 * panel, 111),
                "Exterior / fixed hanging rim"
                if not panel
                else "Cutaway / same simulation; front fabric hidden",
                font=small,
                fill=(32, 50, 68),
            )
        row = report["rows"][frame]
        draw.line((640, 103, 640, 715), fill=(197, 207, 218), width=2)
        draw.rectangle((0, 717, width, height), fill=(20, 34, 47))
        draw.text(
            (22, 729),
            f"t={row['time_s']:.2f}s    |    bag displacement={1000 * row['max_bag_displacement_m']:.1f} mm    |    outside particles={row['outside_particles']}",
            font=small,
            fill="white",
        )
        draw.text(
            (22, 762),
            f"Volume / initial = {row['volume_ratio']:.3f}    |    zero elastic shear modulus    |    bulk modulus = 50 kPa",
            font=small,
            fill=(180, 214, 231),
        )
        proc.stdin.write(np.asarray(image).tobytes())
        if frame in (
            0,
            len(data["bag"]) // 3,
            2 * len(data["bag"]) // 3,
            len(data["bag"]) - 1,
        ):
            image.save(args.directory / f"frame-{frame:04d}.png")
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
