"""Assembly input layouts shared with the contact and model components."""

from vertex_lab.common.arguments import Struct, Tensor


class PlaneState(Struct):
    state = Tensor(
        "PlaneState", lambda d: (d.plane_storage, d.n, 8 if d.analytic else 4, d.worlds)
    )
    active = Tensor("PlaneActive", "plane_storage n worlds", "int32")
    depth = Tensor("PlaneDepth", "plane_storage n worlds")
    table = Tensor("PlaneTable", "worlds plane_storage 22")
    previous_normals = Tensor("PreviousNormals", "worlds plane_storage 3")
    counts = Tensor("Counts", "worlds", "int32")
    planes = Tensor("Planes", "worlds plane_storage 4")
    settings = Tensor("Settings", "worlds 14")
