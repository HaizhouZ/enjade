"""Matched camera, particle positions and simulation times for both solvers."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from film_view import View
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from stflip_optics import WaterView, gl

W, H = 1600, 900
A = "#6be2d1"
B = "#ffbd80"
WHITE = "#eef5fc"
GRAY = "#abc1d3"
LINE = "#2a4055"
BASE = "#081420"


@lru_cache(None)
def font(n, bold):
    face = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + face + ".ttc", n, index=2
    )


def txt(im, x, y, s, size=23, color=WHITE, anchor="lm", bold=False):
    ImageDraw.Draw(im).text((x, y), s, font=font(size, bold), anchor=anchor, fill=color)


def path(im, points, color, width=2):
    ImageDraw.Draw(im).line(
        [tuple(p) for p in points], fill=color, width=width, joint="curve"
    )


def panel(im, tile, k, name, val, color=None):
    col = color or (B if k else A)
    x = 46 + 766 * k
    y = 182
    im.paste(tile, (x, y))
    path(im, [(x, 154), (x, 174)], col, 5)
    txt(im, x + 14, 163, name, 24, col, bold=True)
    txt(im, x + tile.width, 163, val, 23, WHITE, "rm", True)


def pour_tile(v, m, q, poses, g, n):
    p = q[n]
    v.camera([0.368, 0.30, 0.205], 0.472, 0, 0)
    lines = []
    count = 0
    for j in [4, 5, 6, 7, 8, 9, 12, 10, 11]:
        pose = poses[n, j]
        rot = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        if j in (10, 11):
            key = "source" if j == 10 else "receiver"
            r, h, th = m[key + "_dimensions"]
            com = m[key + "_com"]
            profile = np.array(
                [
                    [-r, h / 2],
                    [-r, -h / 2],
                    [r, -h / 2],
                    [r, h / 2],
                    [r - th, h / 2],
                    [r - th, -h / 2 + th],
                    [-r + th, -h / 2 + th],
                    [-r + th, h / 2],
                ]
            )
            points = (
                np.c_[profile[:, 0], np.zeros(8), profile[:, 1]] - com
            ) @ rot.T + pose[:3]
            lines.append(v.project(points))
            if j == 11:
                rel = (p - pose[:3]) @ rot + com
                count = np.sum(
                    (np.linalg.norm(rel[:, :2], axis=1) < r - th + 0.001)
                    & (rel[:, 2] > -h / 2 + th - 0.001)
                    & (rel[:, 2] < h / 2 + 0.001)
                )
        else:
            vertices = g[f"vertices_{j}"] @ rot.T + pose[:3]
            keep = g[f"faces_{j}"]
            # Cut away the front finger for the same longitudinal section as the cup.
            if j in (8, 9):
                continue
            v.mesh(
                vertices,
                keep,
                (0.42, 0.53, 0.61) if j in (7, 8, 9, 12) else (0.79, 0.85, 0.89),
                0.035,
            )
    v.fluid(p, m["dp"])
    im = v.image()
    d = ImageDraw.Draw(im)
    for pts in lines:
        d.polygon(list(map(tuple, pts)), fill="#91b5c7")
        path(im, np.vstack([pts, pts[0]]), "#dfedf5", 2)
    return im, int(count)


def read(folder, name="samples.npz"):
    with np.load(folder / name) as data:
        return dict(data)


def frame(title, sub, t, progress):
    im = Image.new("RGB", (1600, 900), BASE)
    txt(im, 46, 38, "ENJADE     /     ST-FLIP    •    MIMSERVER", 19, A, bold=True)
    txt(im, 44, 92, title, 40, bold=True)
    txt(im, 1554, 40, "Δt   8 ms", 24, GRAY, "rm")
    txt(im, 1554, 92, f"{t:.3f} s", 34, WHITE, "rm", True)
    path(im, [(46, 823), (1554, 823)], LINE, 3)
    path(im, [(46, 823), (46 + 1508 * progress, 823)], A, 3)
    txt(im, 46, 858, sub, 23, GRAY)
    return im


def write(dst, it, fps):
    print(dst, flush=True)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for im in it:
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        assert proc.wait() == 0


def dots(view, p, r, value=None):
    colors = (
        np.array([0.28, 0.73, 0.99])
        if value is None
        else np.array([0.18, 0.57, 1.0])
        + np.clip(value, 0, 1)[:, None] * [0.82, 0.1, -0.83]
    )
    view.particles(p, r, colors)
    return view.image()


def full(case):
    dirs = [root / f"{v}-full" / f"{case}-st-125" for v in versions]
    data = [read(d) for d in dirs]
    metas = [json.loads((d / "run.json").read_text()) for d in dirs]
    stat = [json.loads((d / "report.json").read_text()) for d in dirs]
    views = [WaterView(ctx, 742, 614, 2) for _ in dirs]
    if case == "pour":
        geos = [read(d, "geometry.npz") for d in dirs]
    titles = {
        "pour": "机械臂倒水",
        "dam": "溃坝与爬高",
        "fast": "高速喷头   /   4 m/s",
        "slow": "低速喷头   /   1 m/s",
    }
    if case in ("fast", "slow"):
        titles[case] = (
            titles[case].split("/")[0] + "/   " + str(metas[0]["speed"]) + " m/s"
        )
    n = min(len(a["q"]) for a in data) - 1
    step = 5 if case == "pour" else 2 if case == "dam" else 1
    sub = {
        "pour": "同一机械臂轨迹与杯轴剖面    ·    原始粒子重建    ·    4,576 粒子    ·    6 mm 网格    ·    实时播放",
        "dam": "水头 300 mm    ·    网格 20 mm    ·    0.4 倍速",
        "fast": "网格 6 mm    ·    0.2 倍速    ·    仅显示喷口下方",
        "slow": "网格 6 mm    ·    0.2 倍速    ·    仅显示喷口下方",
    }
    for i in sorted({*range(0, n + 1, step), n}):
        im = frame(titles[case], sub[case], i / 125, i / n)
        for k, (d, m, v) in enumerate(zip(data, metas, views, strict=True)):
            if case == "pour":
                tile, num = pour_tile(v, m, d["raw"], d["poses"], geos[k], i)
                label = f"接水杯内   {num:,}"
            else:
                q = d["q"][i]
                if case == "dam":
                    v.camera([0.805, 0.075, 0.29], 1.75, 0, 15, 0)
                    label = f"前沿   {q[:, 0].max():.3f} m"
                else:
                    v.camera([0.108, 0.108, 0.061], 0.285, -12, 18, 0)
                    q = q[q[:, 2] <= m["outlet"]]
                    label = f"池面初高   {m['level'] * 1000:.0f} mm"
                v.fluid(q, m["dp"])
                tile = v.image()
            panel(
                im,
                tile,
                k,
                ("优化前", "优化后")[k] + f"    {stat[k]['median_ms']:.2f} ms/步",
                label,
                (B, A)[k],
            )
        yield im


def rest():
    dirs = [
        root / "waterrest01-long" / "pour",
        root / f"{versions[1]}-rest125" / "pour",
    ]
    data = [read(d, "trace.npz") for d in dirs]
    rows = [np.loadtxt(d / "motion.csv", skiprows=1, delimiter=",") for d in dirs]
    for i in range(75, 300):
        t = data[0]["t"][i]
        im = frame(
            "倒水结束后    /    俯视原始粒子",
            "显示全部粒子的平面投影    ·    橙色为每隔 30 个编号抽取的示踪粒子    ·    尾迹 0.4 s    ·    速度取最近 0.2 s 三维位移均方根",
            t,
            (i - 75) / 224,
        )
        for k, d in enumerate(data):
            tile = Image.new("RGB", (742, 614), "#0c1f30")
            draw = ImageDraw.Draw(tile)
            for r, col in [(0.065, GRAY), (0.061, WHITE)]:
                a = r * 4450
                draw.ellipse([371 - a, 307 - a, 371 + a, 307 + a], outline=col, width=2)
            p = (d["q"][i - 10 : i + 1, :, :2] - [0.455, 0.30]) * [4450, -4450] + [
                371,
                307,
            ]
            for x, y in p[-1]:
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], "#408dbb")
            for trail in p[:, ::30].transpose(1, 0, 2):
                path(tile, trail, "#f09c57", 2)
                x, y = trail[-1]
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], "#ffe3ab")
            r = rows[k]
            speed = (
                np.sqrt(
                    np.mean(
                        r[(r[:, 0] <= t + 1.0e-6) & (r[:, 0] > t - 0.2 + 1.0e-6), 7]
                    )
                )
                * 1000
            )
            panel(im, tile, k, ("优化前", "优化后")[k], f"{speed:.2f} mm/s", (B, A)[k])
        yield im


names = {
    "shake": "横向晃动后停杯",
    "wave": "驻波衰减",
    "float": "自由浮块",
    "cut": "切开柔性水袋",
    "bag": "柔性水袋",
    "paper": "纤维纸盒盛水",
    "pool": "水滴撞击水面",
    "drop": "水滴撞击固壁",
    "gas": "水滴入水与空气输运",
    "still": "水平静水",
    "cylinder": "圆筒静水",
    "deep": "深水",
    "thin": "单层网格静水",
    "mixed": "绳索、四面体与黏土",
}


def experiment(case):
    dirs = [root / f"{v}-suite" / f"{case}-125-6" for v in versions]
    if case in ("cut", "bag", "paper", "gas"):
        dirs[0] = root / "well00-other" / dirs[0].name
    if a.every_step:
        dirs = [root / f"{v}-capture" / f"{case}-125-6" for v in versions]
    if case == "mixed":
        dirs[0] = dirs[1]
    views = [WaterView(ctx, 742, 614, 2) for _ in dirs]
    data = [read(d) for d in dirs]
    stats = [json.loads((d / "report.json").read_text()) for d in dirs]
    solids = [
        read(d, "solid.npz") if (d / "solid.npz").exists() else None for d in dirs
    ]
    meshes = [
        {
            z: read(d, z + ".npz")
            for z in ["mesh", "opening"]
            if (d / (z + ".npz")).exists()
        }
        for d in dirs
    ]
    n = min(len(d["t"]) for d in data)
    for i in range(n):
        t = data[0]["t"][i]
        assert abs(data[1]["t"][i] - t) < 1e-6
        im = frame(
            names[case],
            "网格 6 mm    ·    粒子间距 3 mm    ·    "
            + (f"{a.fps / 125:.2g} 倍速    ·    " if a.every_step else "")
            + (
                "同一新版本的两种视图    ·    金色绳索，绿色四面体，棕色黏土"
                if case == "mixed"
                else "相同初态与时间    ·    三角面剖视，水面由粒子重建"
            ),
            t,
            (i + 1) / n,
        )
        for k, (v, d, solid) in enumerate(zip(views, data, solids, strict=True)):
            q = d["q"][i]
            b = np.array(stats[k]["settings"]["box"])
            center = b * 0.5
            center[2] = (
                0.032
                if case
                in ("shake", "cylinder", "wave", "thin", "still", "deep", "float")
                else center[2]
            )
            if case in ("bag", "cut", "paper"):
                center[2] = 0.064
            if case == "mixed":
                center[2] = 0.042
            v.camera(center, max(b[0] * 1.45, b[2] * 1.49), -12, 20, 0)
            if solid is not None:
                # Record at step 1, then every fourth/fifth/etc step.
                idx = round(t * 125) - 1
                cut = idx >= len(solid["first"])
                mesh = meshes[k]["opening" if cut else "mesh"]
                points = (
                    solid["second"][idx - len(solid["first"])]
                    if cut
                    else solid["first"][idx]
                )
                tri = mesh["tri"] - (len(mesh["q"]) - len(points))
                if case not in ("mixed", "float"):
                    tri = tri[points[tri].mean(1)[:, 1] > b[1] / 2]
                if case == "mixed":
                    # In this fixture the tetrahedron follows the rod's eight octagonal sections.
                    colour = np.tile([0.8, 0.45, 0.29], (len(tri), 1))
                    colour[tri.min(1) >= len(points) - 68] = [0.96, 0.7, 0.22]
                    colour[tri.min(1) >= len(points) - 4] = [0.62, 0.8, 0.54]
                    v.mesh(points, tri, colour, 0.27)
                else:
                    v.mesh(points, tri, (0.87, 0.49, 0.26), 0.27)
            if case == "mixed" and k == 0:
                tile = dots(v, q, 0.001)
            else:
                v.fluid(q, 0.003)
                tile = v.image()
            label = (
                ("原始粒子", "表面重建")[k]
                if case == "mixed"
                else ("优化前", "优化后")[k]
            )
            panel(im, tile, k, label, f"{len(q):,} 粒子", (B, A)[k])
        yield im


def steps():
    """Raw cross-sections, instantaneous plot and displacement history."""
    groups = []
    for hz, old in [
        (500, "well00-rest500"),
        (250, "waterrest01-long4"),
        (125, "waterrest01-long"),
    ]:
        group = []
        for version in (old, f"{versions[1]}-rest{hz}"):
            folder = root / version / "pour"
            q = read(folder, "trace.npz")
            a = np.loadtxt(folder / "motion.csv", delimiter=",", skiprows=1)
            rate = np.array(
                [
                    np.sqrt(
                        np.mean(
                            a[(a[:, 0] > t - 0.2 + 1.0e-6) & (a[:, 0] <= t + 1.0e-6), 7]
                        )
                    )
                    * 1000
                    for t in q["t"]
                ]
            )
            group.append((q["q"], q["t"], rate))
        groups.append(group)
    for idx in range(75, 300):
        t = groups[0][0][1][idx]
        im = Image.new("RGB", (1600, 900), BASE)
        txt(im, 50, 37, "ENJADE     /     ST-FLIP    •    MIMSERVER", 19, A, bold=True)
        txt(im, 48, 91, "接水杯    /    三档步长", 40, bold=True)
        txt(im, 1550, 86, f"{t:.2f} s", 34, WHITE, "rm", True)
        draw = ImageDraw.Draw(im)
        for j, group in enumerate(groups):
            x0 = 65 + j * 510
            txt(im, x0, 165, ["2 ms", "4 ms", "8 ms"][j], 28, bold=True)
            for k, (q, times, rate) in enumerate(group):
                assert abs(t - times[idx]) < 1.0e-5
                y0 = 222 + k * 165
                col = (B, A)[k]
                txt(im, x0, y0, ["优化前", "优化后"][k], 21, col, bold=True)
                txt(im, x0 + 440, y0, f"{rate[idx]:.2f} mm/s", 23, WHITE, "rm", True)
                draw.rectangle([x0, y0 + 20, x0 + 440, y0 + 125], "#102335")
                coords = q[idx] - [0.455, 0.300, 0.0495]
                section = coords[np.abs(coords[:, 1]) <= 0.006]
                for x, _, z in section:
                    u, v = x0 + 220 + x * 3550, y0 + 120 - z * 3550
                    if y0 + 24 < v < y0 + 124 and x0 + 3 < u < x0 + 437:
                        draw.ellipse((u - 2, v - 2, u + 2, v + 2), col)
                path(
                    im,
                    [
                        (x0 + 4, y0 + 35),
                        (x0 + 4, y0 + 120),
                        (x0 + 436, y0 + 120),
                        (x0 + 436, y0 + 35),
                    ],
                    GRAY,
                    2,
                )
            for exp in (2, 1, 0, -1):
                py = 568 + (2 - exp) * 59
                path(im, [(x0 + 45, py), (x0 + 440, py)], LINE, 1)
                txt(im, x0 + 36, py, f"{10**exp:g}", 16, GRAY, "rm")
            for k, (_, times, rate) in enumerate(group):
                xx = x0 + 45 + (times[74 : idx + 1] - 3.0) / 9 * 395
                yy = 568 + (2 - np.log10(np.maximum(rate[74 : idx + 1], 0.01))) * 59
                path(im, np.stack((xx, yy), 1), (B, A)[k], 3)
            for s0 in (3, 6, 9, 12):
                txt(im, x0 + 45 + (s0 - 3) * 395 / 9, 791, f"{s0}s", 17, GRAY, "mm")
        txt(
            im,
            48,
            855,
            "杯轴附近 12 mm 薄片内的原始粒子    ·    下方为全体粒子最近 0.2 s 的位移速率 RMS，单位 mm/s，对数坐标",
            22,
            GRAY,
        )
        yield im


def diagnostic():
    d = read(root / (versions[1] + "-suite") / "shake-125-6")
    views = [View(ctx, 740, 286) for _ in range(3)] + [WaterView(ctx, 740, 286)]
    for i, t in enumerate(d["t"]):
        im = frame(
            "停杯诊断    /    同步四视图",
            "上排为原始粒子和速度，下排为所在网格压力和光学表面    ·    蓝到橙表示低到高    ·    0.8 s 后停止驱动",
            t,
            (i + 1) / len(d["t"]),
        )
        q = d["q"][i]
        for k, v in enumerate(views):
            v.camera([0.06, 0.06, 0.024], 0.148, 0, 12, 0)
            if k == 3:
                v.fluid(q, 0.003)
                tile = v.image()
            else:
                tile = dots(
                    v,
                    q,
                    0.0011,
                    [
                        None,
                        np.linalg.norm(d["v"][i], axis=1) / 0.25,
                        d["pressure"][i] / 250,
                    ][k],
                )
            x, y = 46 + 766 * (k % 2), 165 + 338 * (k // 2)
            im.paste(tile, (x, y))
            txt(
                im,
                x,
                y - 18,
                [
                    "粒子位置",
                    "速度    0 – 0.25 m/s",
                    "表压    0 – 250 Pa",
                    "各向异性表面",
                ][k],
                21,
                A,
                bold=True,
            )
        yield im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--after", default="well32")
    parser.add_argument("--every-step", action="store_true")
    parser.add_argument("--fps", type=int, default=25)
    a = parser.parse_args()
    root = a.root
    versions = ["well00", a.after]
    ctx = gl.create_standalone_context(require=430, backend="egl")

    def frames():
        for c in a.cases:
            print(c, flush=True)
            if c == "steps":
                yield from steps()
            elif c == "rest":
                yield from rest()
            elif c == "diagnostic":
                yield from diagnostic()
            elif c in names:
                yield from experiment(c)
            else:
                yield from full(c)

    write(a.output, frames(), a.fps)
