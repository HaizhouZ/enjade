"""Bind the cloth-only FB variants without sharing world buffers."""

from functools import lru_cache
from types import SimpleNamespace

from cutlass.cute.runtime import load_module

from enjade.aot.cloth_fb_inventory import NAMES, verify_cloth_fb_inventory
from enjade.aot.dispatch import artifact_directory, runtime_library


def cloth_fb_kernels():
    directory = artifact_directory("hybrid_dat").resolve()
    architecture = runtime_library().manifest["architecture"]
    manifest = verify_cloth_fb_inventory(directory, architecture)
    signatures = tuple(manifest["kernels"][name]["sha256"] for name in NAMES)
    return _load_kernels(directory, architecture, signatures)


@lru_cache(maxsize=1)
def _load_kernels(directory, architecture, signatures):
    # Looking up a CuTe export creates a fresh function with its own CUDA library.
    # Retain both modules and their decoded exports across worlds and resets.
    contact = load_module(str(directory / "any.so"))
    recovery = load_module(str(directory / "recovery.so"))
    return SimpleNamespace(
        modules=(contact, recovery),
        prediction=contact["prediction"],
        outer=contact["outer"],
        predict_planes=contact["predict_planes"],
        response_publish_fused=contact["response_publish_fused"],
        response_birth=contact["response_birth"],
        planes=recovery["planes"],
    )


def bind_cloth_plane(assembly, plane):
    """Use the original radius during assembly and the physical surface elsewhere."""
    plane_radius = plane[0, 0, 3:4]
    geometric_plane = plane[0, 0, 7:8]

    def use_surface():
        plane_radius.copy_(geometric_plane)

    def cloth_plane(call):
        def assemble(*args):
            plane_radius.fill_(0.0005)
            call(*args)
            plane_radius.fill_(0.0)

        return assemble

    for name in ("call_material", "call_contact"):
        if hasattr(assembly, name):
            setattr(assembly, name, cloth_plane(getattr(assembly, name)))

    return use_surface
