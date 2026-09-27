"""BVH traversal publishes incident-free leaves; dense tiles run cache_pair."""

# ruff: noqa: E741
import ast
from pathlib import Path
import tilelang.language.common as T
from .tile_backend import jit
from .tile_search_cache import cache_pair
from .fields import Field


@T.macro
def queue_leaf(kind, left, right, I, Count, world, capacity, Rows, Sizes):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.edge_indices] + right * 4 + h + 2]
    valid = T.alloc_var("int32", init=1)
    for a in T.unroll(1 if kind == 0 else 2):
        for b in T.unroll(1 if kind == 0 else 2, 4):
            if ids[a] == ids[b]:
                valid = 0
    if valid != 0:
        row = T.alloc_var("int32", init=T.atomic_add(Sizes[world], 1, return_prev=True))
        if row < capacity:
            Rows[world, row, 0] = left
            Rows[world, row, 1] = right
        else:
            T.atomic_or(Count[2], 5)


def traversal_source(
    worlds, n, ne, ni, nf, nn, cap, kind, cache_cap, total_nodes, node_offset
):
    tree = ast.parse(Path(__file__).with_name("tile_search_cache.py").read_text())
    fn = next(
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "make_cached_query"
    )
    fn.name = "factory"
    fn.args = ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    constants = dict(
        worlds=worlds,
        n=n,
        ne=ne,
        ni=ni,
        nf=nf,
        nn=nn,
        cap=cap,
        kind=kind,
        cache_cap=cache_cap,
        total_nodes=total_nodes,
        node_offset=node_offset,
        tile=128,
        interleave=False,
    )
    fn.body[:0] = ast.parse("\n".join(f"{k}={v!r}" for k, v in constants.items())).body
    main = next(x for x in fn.body if isinstance(x, ast.FunctionDef))
    main.args.args += (
        ast.parse(
            f'def extra(QueryRows:T.Tensor(({worlds},{cache_cap},2),"int32"),QuerySizes:T.Tensor(({worlds},),"int32")):pass'
        )
        .body[0]
        .args.args
    )
    hits = []

    class Queue(ast.NodeTransformer):
        def visit_Expr(self, node):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "cache_pair"
            ):
                hits.append(1)
                return ast.parse(
                    "queue_leaf(kind,left,right,I,Count,world,cache_cap,QueryRows,QuerySizes)"
                ).body[0]
            return self.generic_visit(node)

    fn = Queue().visit(fn)
    assert len(hits) == 1
    return (
        "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.fields import Field\nfrom vertex_lab.tile_queued_query import queue_leaf\n"
        + ast.unparse(ast.fix_missing_locations(fn))
        + "\n"
    )


@jit
def make_query_filter(
    worlds, n, ne, ni, nf, nn, cap, kind, cache_cap, total_nodes, tile=128
):
    jobs = T.ceildiv(n if kind == 0 else ne, tile)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        AllTree: T.Tensor((worlds * nn, 4), "int32"),
        AllBounds: T.Tensor((worlds * nn, 2, 3), "float32"),
        Cache: T.Tensor((worlds, 2, cache_cap, 3), "int32"),
        Axes: T.Tensor((worlds, 2, cache_cap, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        predict: T.int32,
        QueryRows: T.Tensor((worlds, cache_cap, 2), "int32"),
        QuerySizes: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            for step in T.serial(
                T.ceildiv(T.min(QuerySizes[world], cache_cap), jobs * tile)
            ):
                for j in T.Parallel(tile):
                    row = (step * jobs + bx) * tile + j
                    if row < T.min(QuerySizes[world], cache_cap):
                        cache_pair(
                            kind,
                            QueryRows[world, row, 0],
                            QueryRows[world, row, 1],
                            I,
                            F,
                            Q,
                            Rest,
                            Settings,
                            Cache,
                            Axes,
                            Control,
                            Count,
                            world,
                            cache_cap,
                            slack,
                            predict,
                        )

    return main

