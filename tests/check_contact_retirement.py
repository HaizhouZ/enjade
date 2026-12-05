"""Physical-radius birth, timestep retention and next-step reassessment."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from enjade.common.fields import Field
from enjade.model.scene import Model
from enjade.solver.runtime import Simulation, SimulationCfg


def check_batch(b, separated_trial=False, thickness=0.):
    slots = b.contact
    h = slots.history
    I = b.integration.integers
    world = slots.world_group[0]
    tri = I[0, world.header[Field.surface_tri_indices]:][:3].numpy().astype(np.int32)
    point = next(v for v in range(4) if v not in tri.tolist())
    b.integration.scalars[:, world.header[Field.collision_thickness] + point] = thickness
    meta = int(I[0, Field.contact_features])
    face = int(I[0, meta + 1])
    cap = h.ids.shape[2]
    h.keys[:, :, 0] = np.array([[point, face]], np.int32)
    h.ids[:, :, 0] = np.r_[point, tri].astype(np.int32)[None]
    h.weights[:, :, 0] = np.array([[1, -.5, -.25, -.25]], np.float32)
    h.data[:, 3:5, 0] = np.array([[point, face]], np.int32).view(np.float32)
    h.state[:, 0, :] = np.array([0, 0, 7, 200, 0, 0, 1, 1], np.float32)
    h.control[:, 1] = 1
    h.previous[:, 0] = 0
    h.rows[:, 0] = 0
    h.free_count.fill_(cap - 1)
    b.integration.settings[:, 0] = .0005
    b.integration.settings[:, 1] = .0015
    slots.search_pages.Sizes.zero_()

    def refresh(height, first=0):
        for pos in (b.integration.positions, b.integration.trial):
            pos[:, point, 2] = height
        # Full native geometry/support/response/assembly, without a solve or timestep.
        b.prepare_outer(first)

    refresh(.0004 + thickness, 1)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
    slots.finish()
    np.testing.assert_array_equal(h.state[:, 0, 7].numpy(), 1)
    refresh(.0004 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
    slots.finish()
    # Positive force and full episode must not keep a separated row alive.
    if separated_trial:
        b.integration.positions[:, point, 2] = .0004 + thickness
        b.integration.trial[:, point, 2] = .003
        b.prepare_outer(0)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
        np.testing.assert_array_equal(h.free_count.numpy(), cap - 1)
        # Trial crosses back into contact without retiring/rebirthing its history.
        refresh(.0004 + thickness)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
    # Once active, both small separation and leaving search margin keep the row
    # and physical history for this step, even after recovered force becomes zero.
    for height in (.0008 + thickness, .003 + thickness):
        refresh(height)
        np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
        np.testing.assert_array_equal(h.state[:, 0, 2].numpy(), 7)
        slots.inputs[:, 0, 17:20] = np.array([0, 0, 7], np.float32)
        slots.finish()
    slots.inputs[:, 0, 17:20] = np.array([0, 0, 0], np.float32)
    slots.finish()
    refresh(.003 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(h.state[:, 0, :3].numpy(), 0)
    # Next timestep reassesses geometry even if trial penetrates.
    b.integration.positions[:, point, 2] = .0008 + thickness
    b.integration.trial[:, point, 2] = -.001
    b.prepare_outer(1)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 0)
    np.testing.assert_array_equal(h.free_count.numpy(), cap)
    np.testing.assert_array_equal(h.order_rank[:, :4].numpy(), -1)
    offsets = b.assembly.local.contact_offsets.numpy()
    ends = b.assembly.data.contact_ends.numpy()
    np.testing.assert_array_equal(ends, offsets[:, :ends.shape[1]])
    np.testing.assert_array_equal(b.integration.status[:, 2].numpy(), 0)
    # The candidate remains searchable: outside cannot be born, inside can.
    slots.search_pages.Sizes[:, 0] = 1
    slots.search_pages.Queue[:, 0, 0] = point
    slots.search_pages.Queue[:, 0, 1] = 0
    refresh(.0008 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 0)
    refresh(.0004 + thickness)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_array_equal(b.integration.status[:, 2].numpy(), 0)
    return dict(worlds=len(slots.world_group), retained_force_N=7,
                inside_distance_mm=.4, retired_distance_mm=.8,
                half_thickness_mm=thickness*1000,retired_rows=1,reborn_inside=1,step_retained_outside_margin=True,zero_force_retained_within_step=True,
                stale_incidence=False)


def check(form='fb', separated_trial=False, thickness=0.):
    q = np.array([[.25, .25, .0004], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    m = Model.mesh(q, np.array([[1, 2, 3]], np.int32))
    m.contact.capacity = 16
    m.contact.normal_form = form
    m.contact.force_decay = False
    sim = Simulation(m, cfg=SimulationCfg(sweeps=1, gravity=(0, 0, 0)), cache_capacity=1024)
    for b in sim.solvers:
        print(form, 'trial-separated' if separated_trial else 'both-separated', check_batch(b,separated_trial,thickness))


if __name__ == '__main__':
    for form in ('minmap', 'fb'):
        check(form)
        check(form, True)
        check(form, True, .0005)
