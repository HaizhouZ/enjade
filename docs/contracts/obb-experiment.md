# Discrete OBB candidate experiment (not a production path)

Authorized 2026-10-16 as an experiment only. Read DOBB-BVH, arXiv:2506.22849v1.
The reference uses discrete rotations shared by children, conservative projection
proxies, and hardware ray/box traversal. Ray speedups do not imply collision gains.

First measure whether oriented leaf bounds can reject enough of the *current*
AABB output to justify changing hierarchy traversal. Capture live sparse/dense
Franka VT and EE queries, preserving their swept endpoints, curvature padding,
physical margin and retained-cache slack. Use a discrete rotation table and one
rotation index plus six extents per primitive. GPU preparation selects the
smallest-area box from that table. GPU filtering projects the opposite swept
primitive into this box; conservative projection padding preserves the input
motion envelope. Independent double-precision projection checks every decision.
Report source candidates, retained/rejected candidates, build/filter/combined GPU
cost and storage. This is an isolated leaf-filter feasibility experiment, not a
DOBB-BVH reproduction or evidence of faster hierarchical traversal. A successful
leaf test is a prerequisite to a subsequent full tree replacement; no production
filter, topology, contact identity or solver changes are authorized by this file.
