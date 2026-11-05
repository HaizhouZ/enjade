"""Invoke raw ABI oracles on supplied buffers, independently of runtime owners."""

from collections.abc import Sequence
from dataclasses import dataclass


def invoke(program, *args, views=None, scalars=()):
    values = list(args)
    for index, shape in (views or {}).items():
        values[index] = values[index].view(shape)
    return program(*values, *scalars)


@dataclass(frozen=True)
class KernelSignature:
    argument_names: Sequence[str]


@dataclass
class DATFixture:
    """Inputs for isolated DAT macro tests, independent of production ownership."""

    D: object = None
    Curve: object = None
    Coefficients: object = None
    Previous: object = None
    Next: object = None
    Active: object = None
    ActiveCount: object = None
    Status: object = None


def block_fixture(values, nq, passes):
    """Bind isolated numerical inputs without constructing a robot scene."""
    from vertex_lab.aot.dispatch import programs
    from vertex_lab.common import runtime as gpu
    from vertex_lab.common.fields import Field
    from vertex_lab.contact.data import ContactCandidatesData, DATIterationData
    from vertex_lab.model.joint_dat import JointBlockStep
    from vertex_lab.solver.data import IntegrationData

    block = JointBlockStep()
    block.Raw = values["Raw"]
    block.Bound = values["Bound"]
    block.Budget = values["Budget"]
    block.SoftId = values["SoftId"]
    block.Soft = values["Soft"]
    block.Scale = values["Scale"]
    block.Rows = values["Rows"]
    block.Work = values["Work"]
    block.Local = values["Local"]
    block.integration = IntegrationData(
        scalars=values["F"], factors=values["AcceptedSoft"], status=values["Status"]
    )
    block.candidates = ContactCandidatesData(
        I=values["I"], Geometry=gpu.empty((1, 1, 10)),
        Coefficients=values["Coefficients"], Active=values["Active"],
        ActiveCount=values["ActiveCount"],
    )
    block.iteration = DATIterationData()
    block.iteration.Caps = values["Caps"]
    worlds, _, rows = block.Local.shape
    soft_count = int(values["I"][0, Field.soft_vertex_count].item())
    block.jobs = min(
        128, max(1, gpu.device_properties().multi_processor_count // worlds),
        max(1, (rows + 1023) // 1024),
    )
    block.JointPrevious = gpu.zeros((worlds, nq))
    block.JointNext = gpu.zeros((worlds, nq))
    block.running0 = gpu.zeros((worlds,), dtype="int32")
    block.running1 = gpu.zeros((worlds,), dtype="int32")
    block.Basis = gpu.zeros((worlds, nq), dtype="int32")
    block.BasisInverse = gpu.zeros((worlds, nq, nq))
    block.BasisBudget = gpu.zeros((worlds, nq))
    block.soft0 = gpu.zeros((worlds, soft_count))
    block.soft1 = gpu.zeros_like(block.soft0)
    kernels = programs().model.joint_block
    block.iterations = tuple(
        (kernels.bind_kernel_propagate(block, nq, soft_count != 0, parity),
         kernels.bind_kernel_finish(block, nq, parity))
        for parity in (0, 1)
    )
    block.rounds = min(passes, 1) if soft_count == 0 else passes
    block.streams = [gpu.Stream() for _ in range(2, block.rounds, 2)]
    block.FinalSoft = values["AcceptedSoft"]
    values.update(
        Output=block.JointPrevious,
        JointPrevious=block.JointPrevious,
        JointNext=block.JointNext,
        Basis=block.Basis,
        BasisInverse=block.BasisInverse,
        BasisBudget=block.BasisBudget,
        SoftA=block.soft0,
        SoftB=block.soft1,
        RunningA=block.running0,
        RunningB=block.running1,
    )
    return block
