"""Integration gates: persistence, material ownership, graph/eager and viser commands."""

import json
from pathlib import Path
import sys
import tempfile
import urllib.request
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, cloth
from vertex_lab.runtime import Simulation
from vertex_lab.viewer import Viewer


def run():
    volume = Model.mesh(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], tets=[[0, 1, 2, 3]]
    )
    assert len(volume.data["tri_indices"]) == 4
    assert not np.any(volume.data["tri_materials"])
    assert not np.any(volume.data["edge_bending_properties"])
    model = cloth(3, ground=False)
    model.contact.capacity = 128
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.npz"
        model.save(path)
        restored = Model.load(path)
    for key in model.data:
        np.testing.assert_array_equal(model.data[key], restored.data[key])
    eager = Simulation([model, model.clone()], sweeps=2, substeps=2)
    graph = Simulation([model, model.clone()], sweeps=2, substeps=2)
    graph.enable_graph()
    for _ in range(3):
        eager.step()
        graph.step()
    for a, b in zip(eager.worlds, graph.worlds):
        np.testing.assert_allclose(a.positions(), b.positions(), atol=1e-7, rtol=0)
    assert abs(graph.time - 6 / 240) < 1e-12
    first, second = graph.worlds
    before = second.args[1].cpu().numpy().copy()
    first.update_material("tri_materials", first.model.data["tri_materials"] * 1.5)
    first.update_contact(friction=0.7)
    np.testing.assert_array_equal(second.args[1].cpu().numpy(), before)
    assert second.model.contact.friction == 0.5
    view = Viewer(graph, port=18080)
    try:
        port = view.server.get_port()
        assert (
            urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=10).status == 200
        )
        old = graph.time
        view.update(graph=False)
        assert graph.time == old
        view.commands.put(("step", None))
        view.update(graph=False)
        assert graph.time > old
        view.commands.put(("vertex", 4))
        view.commands.put(("drag", True))
        view.update(graph=False)
        target = graph.worlds[0].positions()[4] + np.array([0, 0, 0.01])
        view.commands.put(("target", target))
        view.update(graph=False)
        assert graph.worlds[0].force.cpu().numpy()[4, 2] > 0
        view.commands.put(("material", 1.2))
        view.update(graph=False)
        view.commands.put(("reset", None))
        view.update(graph=False)
        assert graph.time == 0 and not view.drag
        np.testing.assert_array_equal(graph.worlds[0].positions(), model.rest)
    finally:
        view.server.stop()
    return dict(
        model_roundtrip=True,
        material_world_isolation=True,
        graph_eager_equivalence=True,
        substep_time=True,
        viser_http=True,
        viser_pause_step_drag_material_reset=True,
        scope="Callbacks delivered through simulation-owned queue; browser rendering checked separately.",
    )


if __name__ == "__main__":
    result = run()
    Path("results/runtime-interfaces.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
