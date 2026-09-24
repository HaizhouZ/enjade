# ruff: noqa: E741
# I is the packed integer input, matching the preserved CUDA oracle.
"""Exact contact branch agreement with the preserved CUDA contact expressions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.tile_math import contact
from vertex_lab.kernels import SOURCE
from throughput import Work

ORACLE = r"""
__device__ void branches(int e,const int* I,const float* F,const float* Q,const float* L,const float* K,int* out){
  vl::V x,old;
  for(int j=0;j<4;j++) {int v=I[I[17]+4*e+j];if(v>=0){float w=F[I[44]+4*e+j];x+=vl::load(Q,v)*w;old+=vl::load(F+I[33],v)*w;}}
  vl::V slip=x-old-vl::load(F+I[47],e), n=vl::load(F+I[45],e), lam=vl::load(L,e);
  const float* p=F+I[46]+7*e;
  float depth=p[5]-vl::dot(n,x), eff=depth<0?depth:depth-p[4]*p[3];
  float oldn=vl::dot(lam,n), fn=fmaxf(0.f,oldn+K[e]*eff);
  vl::V tangent=lam-n*oldn-K[e]*(slip-n*vl::dot(n,slip));
  float length=vl::norm(tangent),limit=p[1]*fn;
  vl::V f=vl::projected(depth,slip,n,K[e],p[1],lam,p[3],p[4]);
  out[4*e]=depth<0;out[4*e+1]=length>limit && length>0;
  out[4*e+2]=vl::dot(f,n)>0;out[4*e+3]=vl::dot(n,slip)<0;
}
"""


@tilelang.jit(
    compile_flags=["--fmad=true"],
    pass_configs={"tl.disable_safe_memory_legalize": True},
)
def make(n: int, count: int, native: bool, source: str):
    ni, nf = T.dynamic("ni nf")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        L: T.Tensor((count, 3), "float32"),
        K: T.Tensor((count,), "float32"),
        Out: T.Tensor((count, 4), "int32"),
    ):
        with T.Kernel(T.ceildiv(count, 128), threads=128) as bx:
            if native:
                T.import_source(source)
            for i in T.Parallel(128):
                e = bx * 128 + i
                if e < count:
                    if native:
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "branches",
                                e,
                                I.access_ptr("r"),
                                F.access_ptr("r"),
                                Q.access_ptr("r"),
                                L.access_ptr("r"),
                                K.access_ptr("r"),
                                Out.access_ptr("w"),
                            )
                        )
                    else:
                        f = T.alloc_local((3,), "float32")
                        h = T.alloc_local((3, 3), "float32")
                        flags = T.alloc_local((4,), "int32")
                        for j in T.unroll(3):
                            f[j] = 0.0
                            for k in T.unroll(3):
                                h[j, k] = 0.0
                        contact(e, 0, I, F, Q, L, K, F[I[48]], f, h, flags)
                        for j in T.unroll(4):
                            Out[e, j] = flags[j]

    return main


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in a.inputs:
        w = Work(path)
        nc = len(w.a["contact_lam"])
        native = make(w.n, nc, True, SOURCE + ORACLE)
        tile = make(w.n, nc, False, "")
        expected = torch.zeros((nc, 4), device="cuda", dtype=torch.int32)
        actual = torch.zeros_like(expected)
        for c in range(w.nc):
            w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
            args = [w.args[i] for i in [0, 1, 2, 5, 6]]
            native(*args, expected)
            tile(*args, actual)
            ref = expected.cpu().numpy()
            got = actual.cpu().numpy()
            np.testing.assert_array_equal(got, ref)
            row = dict(
                input=str(path),
                color=c,
                contacts=nc,
                negative_depth=int(got[:, 0].sum()),
                friction_clamped=int(got[:, 1].sum()),
                active=int(got[:, 2].sum()),
                damping=int((got[:, 2] * got[:, 3]).sum()),
                disagreements=0,
            )
            rows.append(row)
            print(row, flush=True)
    (a.output / "checks.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
