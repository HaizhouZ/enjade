# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""MPM bindings for the shared contact response kernels."""
from enjade.aot.declarations import kernel_exports
from enjade.contact.contact_area import aot_arguments as aot_arguments, response_launchers

evaluate_planes, evaluate_mesh = response_launchers(mpm=True)
evaluate_planes.__module__ = evaluate_mesh.__module__ = __name__


def aot_exports():
    return kernel_exports("contact_mpm_response", evaluate_planes, evaluate_mesh)
