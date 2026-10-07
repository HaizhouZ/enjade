"""Prepare isolated PSD candidates without modifying the production solver."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import ast

BASE = Path("results/franka-fixture-attribution/source-f2d3798/src")
OUT = Path("results/library-psd-comparison")
VARIANTS = (
    "analytic",
    "old-normal",
    "motosim",
    "motosim-structured",
    "libuipc",
    "libuipc-structured",
    "libuipc-analytic",
    "ipc-abs",
    "ipc-abs-structured",
    "ipc-abs-analytic",
)

LIBUIPC = Path("/tmp/vertex-libuipc-reference")
MOTO = Path("/home/harper/Documents/moto_sim")
IPC = Path("/tmp/vertex-ipc-toolkit")


def library_sources(variant):
    if variant.startswith("motosim"):
        paths = [MOTO / "include/motosim/math/shell_psd.hpp"]
    elif variant.startswith("libuipc"):
        paths = [
            LIBUIPC / "src/backends/cuda/cuda_tool/eigen/evd.h",
            LIBUIPC / "src/backends/cuda/utils/make_spd.h",
        ]
    elif variant.startswith("ipc-abs"):
        paths = [IPC / "src/ipc/utils/eigen_ext.tpp"]
    else:
        paths = []
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def device_header(dest, variant):
    structured = variant.endswith("-structured")
    method_name = variant.removesuffix("-structured")
    evd_path = LIBUIPC / "src/backends/cuda/cuda_tool/eigen/evd.h"
    spd_path = LIBUIPC / "src/backends/cuda/utils/make_spd.h"
    moto_path = MOTO / "include/motosim/math/shell_psd.hpp"
    ipc_path = IPC / "src/ipc/utils/eigen_ext.tpp"
    evd = evd_path.read_text().replace("#include <type_define.h>", "")
    spd = (
        spd_path.read_text()
        .replace("#include <type_define.h>", "")
        .replace("#include <cuda_tool/cuda_tool.h>", "")
    )
    prefix = """#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#define UIPC_GENERIC __host__ __device__
namespace uipc { using Float=double; using Eigen::Matrix; using Eigen::Vector; }
"""
    (dest / "library_sources.cuh").write_text(
        prefix + evd + "\n" + spd + "\n" + moto_path.read_text()
    )
    method = {"motosim": 0, "libuipc": 1, "ipc-abs": 2}[method_name]
    header = dest / "psd_library_device.cuh"
    header.write_text(
        f"#define VERTEX_PSD_METHOD {method}\n"
        + Path(
            "tests/robot/psd_library_structured.cuh"
            if structured
            else "tests/robot/psd_library_device.cuh"
        ).read_text()
    )
    backend = dest / "vertex_lab/tile_backend.py"
    text = backend.read_text().replace(
        '"--fmad=true", "-lineinfo"',
        f'"--fmad=true", "-lineinfo", "-I/usr/include/eigen3", "-include", {str(header.resolve())!r}',
    )
    backend.write_text(text)
    return {
        str(q): hashlib.sha256(q.read_bytes()).hexdigest()
        for q in (evd_path, spd_path, moto_path, ipc_path)
    }


def structured_sources(math, action, dest):
    shutil.copy(
        "tests/robot/psd_motosim_structured.py",
        dest / "vertex_lab/psd_motosim_structured.py",
    )
    s = math
    s = "from .psd_motosim_structured import stretch_correction\n" + s
    marker = "        outer(hh, normal, normal, -normal_excess)\n"
    assert s.count(marker) == 1
    s = s.replace(
        marker,
        marker
        + """        axes = T.alloc_local((2,3), "float32")
        rotation = T.alloc_local((2,2), "float32")
        delta = T.alloc_local((3,), "float32")
        stretch_correction(geometry, mu, ln, s, axes, rotation, delta)
        w0 = T.alloc_var("float32", init=m0*rotation[0,0]+m1*rotation[1,0])
        w1 = T.alloc_var("float32", init=m0*rotation[0,1]+m1*rotation[1,1])
        for i in T.unroll(3):
            for j in T.unroll(3):
                hh[i,j] += delta[0]*w0*w0*axes[0,i]*axes[0,j] + delta[2]*w1*w1*axes[1,i]*axes[1,j] + delta[1]*w0*w1*(axes[0,i]*axes[1,j]+axes[1,i]*axes[0,j])
""",
    )
    ast.parse(s)
    math = s
    s = action
    s = "from .psd_motosim_structured import stretch_correction\n" + s
    start = s.index(
        "        for i in T.unroll(3):\n            value =",
        s.index("def elastic_action("),
    )
    s = (
        s[:start]
        + """        stretch_force = T.alloc_local((3,), "float32")
        if kind == 0:
            axes = T.alloc_local((2,3), "float32")
            rotation = T.alloc_local((2,2), "float32")
            delta = T.alloc_local((3,), "float32")
            stretch_correction(geometry, material.coefficients[0], material.coefficients[3], material.coefficients[3]*(geometry[7,0]-material.coefficients[4]), axes, rotation, delta)
            g0 = T.alloc_var("float32", init=0)
            g1 = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                g0 += axes[0,k]*(rotation[0,0]*v[0,k]+rotation[1,0]*v[1,k])
                g1 += axes[1,k]*(rotation[0,1]*v[0,k]+rotation[1,1]*v[1,k])
            w0 = T.alloc_var("float32", init=m[0]*rotation[0,0]+m[1]*rotation[1,0])
            w1 = T.alloc_var("float32", init=m[0]*rotation[0,1]+m[1]*rotation[1,1])
            for k in T.unroll(3):
                stretch_force[k] = axes[0,k]*w0*(delta[0]*g0+delta[1]*g1)+axes[1,k]*w1*(delta[1]*g0+delta[2]*g1)
"""
        + s[start:]
    )
    s = s.replace(
        "                value -= normal[i] * normal_action",
        "                value -= normal[i] * normal_action\n                value += stretch_force[i]",
    )
    ast.parse(s)
    action = s
    return math, action


def prepare(output=OUT):
    OUT = output
    OUT.mkdir(exist_ok=True)
    manifest = {}
    for variant in VARIANTS:
        dest = OUT / variant / "src"
        shutil.copytree(BASE, dest, ignore=shutil.ignore_patterns("__pycache__"))
        path = dest / "vertex_lab/tile_math.py"
        math = path.read_text()
        apath = dest / "vertex_lab/tile_local_pcg.py"
        action = apath.read_text()
        if variant == "old-normal":
            start = math.index('    scale = T.alloc_var("float32", init=s / J)')
            end = math.index("    for k in T.unroll(3):\n        normal[k]", start)
            math = (
                math[:start]
                + """    scale = T.alloc_var("float32", init=T.max(0.0, s) / J)
    correction[0] = correction[3] - mu - scale * bb
    correction[1] = scale * ab
    correction[2] = correction[3] - mu - scale * aa
"""
                + math[end:]
            )
        elif variant == "motosim-structured":
            math, action = structured_sources(math, action, dest)
        elif variant in (
            "motosim",
            "libuipc",
            "ipc-abs",
            "libuipc-structured",
            "ipc-abs-structured",
            "libuipc-analytic",
            "ipc-abs-analytic",
        ):
            if not variant.endswith("-analytic"):
                device_header(dest, variant)
            helper = (
                Path("tests/robot/psd_spectral_macros.py")
                .read_text()
                .replace(
                    "POSITION_SPACE = False",
                    f"POSITION_SPACE = {variant != 'motosim'}",
                )
            )
            if variant.endswith("-structured"):
                helper = helper.replace(
                    'p.access_ptr("r"),', 'p.access_ptr("r"), geometry.access_ptr("r"),'
                )
            (dest / "vertex_lab/psd_spectral_experiment.py").write_text(helper)
            math = (
                "from .psd_spectral_experiment import spectral_matrix, spectral_weights\n"
                + math
            )
            start = math.index(
                '        normal = T.alloc_local((3,), "float32")',
                math.index("def membrane_prepared("),
            )
            end = math.index("        if material.flags & 2 != 0:", start)
            math = (
                math[:start]
                + """        projected = T.alloc_local((6, 6), "float32")
        weights = T.alloc_local((2,), "float32")
        spectral_matrix(geometry, p, mu, ln, s, projected)
        spectral_weights(order, p, weights)
        for i in T.unroll(3):
            for j in T.unroll(3):
                hh[i,j] = 0
                for a in T.unroll(2):
                    for b in T.unroll(2):
                        hh[i,j] += weights[a]*projected[3*a+i,3*b+j]*weights[b]
"""
                + math[end:]
            )
            action = (
                "from .psd_spectral_experiment import spectral_matrix, spectral_weights\n"
                + action
            )
            start = action.index(
                '        normal = T.alloc_local((3,), "float32")',
                action.index("def elastic_action("),
            )
            end = action.index(
                "        for i in T.unroll(3):\n            value =", start
            )
            action = (
                action[:start]
                + """        projected_force = T.alloc_local((3,), "float32")
        if kind == 0:
            projected = T.alloc_local((6,6), "float32")
            weights = T.alloc_local((2,), "float32")
            row_weights = T.alloc_local((2,), "float32")
            compact = T.alloc_local((2,3), "float32")
            spectral_matrix(geometry, material.rest_inverse, material.coefficients[0], material.coefficients[3], material.coefficients[3]*(geometry[7,0]-material.coefficients[4]), projected)
            spectral_weights(element.corner, material.rest_inverse, row_weights)
            for a in T.unroll(2):
                for k in T.unroll(3): compact[a,k] = 0
            for c in T.unroll(3):
                spectral_weights(c, material.rest_inverse, weights)
                for a in T.unroll(2):
                    for k in T.unroll(3): compact[a,k] += weights[a]*p[c,k]
            for i in T.unroll(3):
                projected_force[i] = 0
                for a in T.unroll(2):
                    for b in T.unroll(2):
                        for j in T.unroll(3):
                            projected_force[i] += row_weights[a]*projected[3*a+i,3*b+j]*compact[b,j]
"""
                + action[end:]
            )
            marker = "            for a in T.unroll(dim):\n                if material.flags & 2 != 0:"
            assert action.count(marker) == 1
            action = action.replace(
                marker,
                "            if kind == 0:\n                value = projected_force[i]\n"
                + marker,
            )
            start = action.index("            if kind == 0:\n                value +=")
            end = action.index("            acc[i] += material.measure * value", start)
            action = action[:start] + action[end:]
        if variant in ("libuipc-analytic", "ipc-abs-analytic"):
            helper = (
                Path("tests/robot/psd_rank_projection.py")
                .read_text()
                .replace(
                    "ABSOLUTE = False", f"ABSOLUTE = {variant.startswith('ipc-abs')}"
                )
            )
            (dest / "vertex_lab/psd_rank_projection.py").write_text(helper)
            old_import = (
                "from .psd_spectral_experiment import spectral_matrix, spectral_weights"
            )
            new_import = "from .psd_spectral_experiment import spectral_weights\nfrom .psd_rank_projection import rank_matrix as spectral_matrix"
            math = math.replace(old_import, new_import)
            action = action.replace(old_import, new_import)
        ast.parse(math)
        ast.parse(action)
        path.write_text(math)
        apath.write_text(action)
        changes = {
            str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in dest.rglob("*")
            if p.is_file() and p.suffix in (".py", ".cuh")
            if not (BASE / p.relative_to(dest)).exists()
            or p.read_bytes() != (BASE / p.relative_to(dest)).read_bytes()
        }
        manifest[variant] = dict(
            changes=changes,
            library_sources=library_sources(variant),
        )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare"])
    ap.add_argument("--output", type=Path, default=OUT)
    a = ap.parse_args()
    prepare(a.output)
