"""Independent geometry, material and prior oracles for precompiled kernels."""

import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute

from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field


def check_materials(programs):
    checks = []
    for worlds, count in ((1, 1), (3, 7)):
        header = np.zeros(64 + count * 11, np.int32)
        floats = []

        def field(index, values):
            header[index] = len(floats)
            floats.extend(np.asarray(values, np.float32).ravel())

        field(Field.length_scale, [1])
        field(Field.tri_poses, np.tile(np.eye(2).ravel(), count))
        field(Field.tri_areas, np.ones(count) * 0.5)
        field(Field.tri_materials, np.tile([2, 3, 0.1, 0, 0], count))
        field(Field.edge_rest_length, np.ones(count))
        field(Field.edge_rest_angle, np.ones(count) * 0.2)
        field(Field.edge_bending_properties, np.tile([0.4, 0.05], count))
        field(Field.tet_poses, np.tile(np.eye(3).ravel(), count))
        field(Field.tet_materials, np.tile([7, 11, 0.2], count))
        q = np.array([[0, 0, 0], [1.2, 0, 0], [0, 0.8, 0], [0, 0, 1.1]], np.float32)
        field(Field.old_q, q)
        field(Field.prior_tri_metric, np.zeros((count, 3)))
        field(Field.prior_edge_angle, np.zeros((count, 2)))
        end = 64
        for index, indices in ((Field.tri_indices, [0, 1, 2]),
                               (Field.edge_indices, [2, 3, 0, 1]),
                               (Field.tet_indices, [0, 1, 2, 3])):
            values = np.tile(indices, count)
            header[index] = end
            header[end:end + len(values)] = values
            end += len(values)

        I = rt.tensor(np.tile(header, (worlds, 1)))
        F = rt.tensor(np.tile(np.asarray(floats, np.float32), (worlds, 1)))
        error = rt.zeros(1, dtype=rt.int32)
        scales = rt.zeros(16)
        elements = rt.zeros((3 * count, 17), dtype=rt.uint32)
        edge_flags = rt.zeros(count, dtype=rt.int32)
        angles = rt.zeros((count, worlds))
        prep = programs.assembly.preparation
        stream = cuda.CUstream(rt.current_stream().cuda_stream)
        ii, ff, ss, ee, aa, mm, flags = (cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)
            for value in (I, F, scales, elements, angles, error, edge_flags))
        prep.scales(ii, ff, ss, count, count, stream)
        prep.triangle_elements(ii, ff, ss, aa, mm, ee, count, stream)
        prep.edge_inputs(ii, ff, ss, aa, mm, flags, stream)
        np.testing.assert_array_equal(edge_flags.numpy(), 1)
        edge_flags.copy_(np.cumsum(edge_flags.numpy(), dtype=np.int32))
        prep.edge_elements(ii, ff, ss, ee, flags, count, stream)
        prep.tetrahedron_elements(ii, ee, count, count, count, stream)
        records = elements.numpy()
        np.testing.assert_array_equal(records[:count, :3], np.tile([0, 1, 2], (count, 1)))
        np.testing.assert_array_equal(records[count:2*count, :4], np.tile([2, 3, 0, 1], (count, 1)))
        np.testing.assert_array_equal(records[2*count:, :4], np.tile([0, 1, 2, 3], (count, 1)))
        np.testing.assert_allclose(records[:count, 11:14].copy().view(np.float32),
                                   np.tile([2, 3, 0.1], (count, 1)), rtol=2e-6)
        np.testing.assert_allclose(records[count:2*count, 11:13].copy().view(np.float32),
                                   np.tile([0.4, 0.05], (count, 1)), rtol=2e-6)
        prior0 = rt.zeros((count, worlds, 4))
        prior1 = rt.zeros((count, worlds, 2))
        programs.assembly.local.prior(ii, ff, mm, cute.runtime.from_dlpack(prior0).mark_layout_dynamic(leading_dim=2),
                                      cute.runtime.from_dlpack(prior1).mark_layout_dynamic(leading_dim=2), aa, ss, stream)
        membrane = np.array([1.2**2 - 1, 0, 0.8**2 - 1, 0], np.float32)
        for world in range(worlds):
            np.testing.assert_allclose(prior0[:, world].numpy(), np.tile(membrane, (count, 1)), atol=3e-7)
            np.testing.assert_allclose(prior1[:, world, 0].numpy(), -np.pi / 2 - 0.2, atol=3e-7)
        np.testing.assert_array_equal(error.numpy(), 0)
        checks.append(dict(material_worlds=worlds, elements=count))
    return checks
