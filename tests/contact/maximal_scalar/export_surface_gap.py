"""Export the three nonanalytic ABD plane updates used by this single-world fixture."""
from pathlib import Path
import sys
from cutlass import cute

directory = Path(sys.argv[1])
sys.path.insert(0, str(directory))
import surface_gap_vertex as vertex

for mode, name in ((True, 'prediction'), (2, 'continued'), (False, 'outer')):
    arguments = vertex.aot_arguments(vertex.vertex_complete, (mode, 128, False, 12))
    cute.compile(vertex.vertex_complete, *arguments, options='--gpu-arch sm_89 --opt-level 2').export_to_c(str(directory), name)

if sys.argv[2:] == ['ordered']:
    from ordered_plane import admit
    for initial, name in ((True, 'admit_initial'), (False, 'admit_outer')):
        arguments = vertex.aot_arguments(admit, (initial,))
        cute.compile(admit, *arguments, options='--gpu-arch sm_89 --opt-level 2').export_to_c(str(directory), name)
