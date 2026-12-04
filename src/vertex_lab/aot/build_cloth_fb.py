"""Export cloth-offset variants in a dedicated AOT process."""
from pathlib import Path
import sys

from cutlass import cute
from vertex_lab.contact import contact_area, recovery, response
from vertex_lab.solver import vertex_kernels as vertex


def main(directory, arch):
    directory.mkdir(parents=True, exist_ok=True)
    response.CLOTH_FB = True
    variants = (
        (contact_area, contact_area.response_birth, (False,), "response_birth"),
        (contact_area, contact_area.response_publish_fused, (False,), "response_publish_fused"),
        (vertex, vertex.vertex_complete, (True, 128, False, 12), "prediction"),
        (vertex, vertex.vertex_complete, (2, 128, False, 12), "continued"),
        (vertex, vertex.vertex_complete, (False, 128, False, 12), "outer"),
        (vertex, vertex.predict_planes, (256, 12), "predict_planes"),
        (recovery, recovery.planes, (12, False), "planes"),
    )
    for module, fn, choices, name in variants:
        args = module.aot_arguments(fn, choices)
        cute.compile(fn, *args, options=f"--gpu-arch {arch} --opt-level 2").export_to_c(str(directory), name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
