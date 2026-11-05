"""The rigid DAT switch releases mixed pairs, never only one endpoint."""

import numpy as np
import tilelang.language as T

from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData
from vertex_lab.contact.dat_refine import DATCandidateDetectionAlgo
from vertex_lab.contact.views import DATPairData
from vertex_lab.solver.data import IntegrationData


def acceptance_context(header, scalars, previous, next_):
    acceptance = DATCandidateDetectionAlgo.__new__(DATCandidateDetectionAlgo)
    acceptance.integration = IntegrationData(scalars=scalars)
    acceptance.candidates = ContactCandidatesData(header, None, None, None, None)
    acceptance.iteration = DATIterationData()
    acceptance.iteration.Previous = previous
    acceptance.iteration.Next = next_
    return acceptance


def program():
    @T.prim_func
    def main(
        Header: T.Tensor((1, 256), "int32"),
        Scalars: T.Tensor((1, 1), "float32"),
        Owners: T.Tensor((4,), "int32"),
        Previous: T.Tensor((1, 5), "float32"),
        Next: T.Tensor((1, 5), "float32"),
        Changed: T.Tensor((1,), "int32"),
    ):
        acceptance = acceptance_context(Header, Scalars, Previous, Next)
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                c = T.alloc_local((4,), "float32")
                gaps = T.alloc_local((4,), "float32")
                owners = T.alloc_local((4,), "int32")
                changed = T.alloc_local((1,), "bool")
                for h in T.unroll(4):
                    c[h] = -1.0
                    gaps[h] = 0.2
                    owners[h] = Owners[h]
                acceptance.accept(0, DATPairData(0, c, gaps, owners), changed)
                Changed[0] = T.int32(changed[0])

    return main


if __name__ == "__main__":
    kernel = jit(program)()
    for disabled in (0, 1):
        for rigid in (False, True):
            owners = gpu.tensor([4 if rigid else 0, 1, 2, 3], dtype=gpu.int32)
            previous = gpu.zeros((1, 5))
            next_ = gpu.ones((1, 5))
            changed = gpu.zeros(1, dtype=gpu.int32)
            header = np.zeros((1, 256), np.int32)
            header[0, Field.vertex_count] = 4
            header[0, Field.rigid_dat_disabled] = disabled
            kernel(gpu.tensor(header), gpu.ones((1, 1)), owners, previous, next_, changed)
            actual = next_.numpy()[0]
            expected = np.ones(5)
            if not (disabled and rigid):
                expected[owners.numpy()] = 0.1
            np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)
            assert int(changed.numpy()[0]) == int(not (disabled and rigid))
    print("Mixed-pair and soft-only DAT switch oracles passed")
