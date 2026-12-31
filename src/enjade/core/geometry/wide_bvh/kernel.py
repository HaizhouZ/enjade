"""AOT construction of the eight-way traversal topology."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteStreamLike

from enjade.core.geometry.wide_bvh.components import WideChildren
from enjade.core.geometry.wide_bvh.spec import WideBvhSpec


@aot_kernel("contact_bvh_wide_children")
class WideChildrenKernel(CuteKernel[WideBvhSpec]):
    @classmethod
    def default_spec(cls) -> WideBvhSpec:
        return WideBvhSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="wide_children",
            tensors=(
                SymbolicTensorSpec("tree", "pointer", (), 1, "read"),
                SymbolicTensorSpec("children", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, nodes: int, worlds: int = 1) -> LaunchConfig:
        assert nodes > 0 and worlds > 0
        return LaunchConfig(
            grid=((nodes * 8 + 127) // 128, worlds, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        tree: Pointer,
        children: Pointer,
        worlds: Int32,
        nodes: Int32,
        tree_world: Int64,
        tree_node: Int64,
        tree_field: Int64,
        children_world: Int64,
        children_node: Int64,
        children_side: Int64,
        children_lane: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if worlds > 0 and nodes > 0:
            tree_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(tree, dtype=cutlass.Int32),
                    cute.make_layout(
                        (worlds, nodes, 4), stride=(tree_world, tree_node, tree_field)
                    ),
                ),
                alignment_bytes=1,
            )
            children_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(children, dtype=cutlass.Int32),
                    cute.make_layout(
                        (worlds, nodes, 2, 8),
                        stride=(
                            children_world,
                            children_node,
                            children_side,
                            children_lane,
                        ),
                    ),
                ),
                alignment_bytes=1,
            )
            self.kernel(tree_view, children_view, nodes).launch(
                grid=(cute.ceil_div(nodes * 8, 128), worlds, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, tree: GMemRead[I32], children: GMemWrite[I32], nodes: Int32
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        node, lane = index // 8, index % 8
        if node < nodes:
            WideChildren(self.spec, tree, children).visit(
                cute.arch.block_idx()[1], node, lane
            )
