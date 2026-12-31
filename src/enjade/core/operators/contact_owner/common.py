"""Reset the contact rows owned by one world."""

from cutlass.cute import Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field
from enjade.core.operators.contact_owner.spec import OwnerSpec


@common_kernel
@cute.jit
def clear_contact_slot(
    w: int | Integer,
    v: int | Integer,
    arg_assembly_data_contact_ends: GMemWrite[I32],
    arg_history_control: GMemReadWrite[I32],
    arg_integration_integers: GMemReadWrite[I32],
    arg_integration_status: GMemWrite[I32],
    arg_plane_data_counts: GMemRead[I32],
    local_n: Int32,
    local_capacity: Int32,
    flags: StatusFlags[OwnerSpec],
) -> None:
    if v < local_n:
        arg_assembly_data_contact_ends.store(
            arg_integration_integers.load(
                (w, arg_integration_integers.load((0, Field.contact_offsets)) + v)
            ),
            (w, v),
        )
    if v == local_n:
        arg_integration_integers.store(
            0,
            (
                w,
                arg_integration_integers.load((0, Field.contact_offsets)) + local_n,
            ),
        )
    if v == 0:
        arg_integration_integers.store(0, (w, Field.candidate_count))
        arg_integration_integers.store(0, (w, Field.contact_count))
        arg_integration_integers.store(0, (w, Field.dat_vertex_count))
        arg_integration_status.store(0, (w, 0))
        arg_integration_status.store(0, (w, 1))
        if cutlass.Int32(arg_plane_data_counts.load(w)) > local_capacity:
            flags.set(w, cutlass.Int32(1))
        if cutlass.Int32(arg_history_control.load((w, 0))) < 2147483647:
            arg_history_control.store(
                cutlass.Int32(arg_history_control.load((w, 0))) + 1, (w, 0)
            )
        else:
            flags.set(w, cutlass.Int32(2))
        arg_history_control.store(0, (w, 1))
        arg_history_control.store(0, (w, 2))
        arg_history_control.store(0, (w, 3))
