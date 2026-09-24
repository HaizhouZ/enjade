"""Diagnostic component forces/Hessians, against native scalar expressions."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.kernels import SOURCE

DIAG = r"""
__device__ void component(int v,int kind,const int* I,const float* F,const float* q,const float* lam,const float* ks,float* ff,float* hh){
 vl::V f;vl::M h;float dt=F[I[48]];
 if(kind==0)for(int j=I[I[11]+v];j<I[I[11]+v+1];j++){int e=I[I[12]+j];vl::membrane(e/3,e%3,I+I[8],F+I[36],F+I[37],F+I[38],q,F+I[33],dt,f,h);}
 if(kind==1)for(int j=I[I[15]+v];j<I[I[15]+v+1];j++){int e=I[I[16]+j];vl::bending(e/4,e%4,I+I[10],F+I[41],F+I[42],F+I[43],q,F+I[33],dt,f,h);}
 if(kind==2)for(int j=I[I[13]+v];j<I[I[13]+v+1];j++){int e=I[I[14]+j];vl::tet(e/4,e%4,I+I[9],F+I[39],F+I[40],q,F+I[33],dt,f,h);}
 if(kind==3)for(int j=I[I[18]+v];j<I[I[18]+v+1];j++){int e=I[I[19]+j];vl::contact(e/4,e%4,I,F,q,lam,ks,dt,f,h);}
 vl::store(ff,v*4+kind,f);for(int j=0;j<9;j++)hh[(v*4+kind)*9+j]=h.v[j];
}
"""


@tilelang.jit(compile_flags=["--fmad=true"])
def kernel(n: int, source: str):
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        L: T.Tensor((nk, 3), "float32"),
        K: T.Tensor((nk,), "float32"),
        Out: T.Tensor((n, 4, 3), "float32"),
        Hout: T.Tensor((n, 4, 3, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as bx:
            T.import_source(source)
            tx = T.get_thread_binding()
            v = bx * 128 + tx
            if v < n:
                for kind in T.serial(4):
                    T.evaluate(
                        T.call_extern(
                            "handle",
                            "component",
                            v,
                            kind,
                            I.access_ptr("r"),
                            F.access_ptr("r"),
                            Q.access_ptr("r"),
                            L.access_ptr("r"),
                            K.access_ptr("r"),
                            Out.access_ptr("w"),
                            Hout.access_ptr("w"),
                        )
                    )

    return main


path = Path(sys.argv[1])
a = dict(np.load(path))
oracle = np.load(path.with_name("force-oracle.npz"))
ip, fp = pack(a)
to = lambda x: torch.as_tensor(x, device="cuda")
I, F = to(ip), to(fp)
q = to(a["trace_q"][0].copy())
L = to(a["contact_lam"])
K = to(a["contact_params"][:, 0].copy())
out = torch.empty((len(q), 4, 3), device="cuda")
h = torch.empty((len(q), 4, 3, 3), device="cuda")
fn = kernel(len(q), SOURCE + DIAG)
rows = []
for c in range(len(a["trace_q"])):
    q.copy_(to(a["trace_q"][c]))
    fn(I, F, q, L, K, out, h)
    f = out.cpu().numpy()
    hv = h.cpu().numpy()
    for kind in range(4):
        err = f[:, kind] - oracle[f"f_{c}"][:, kind]
        errh = hv[:, kind] - oracle[f"h_{c}"][:, kind]
        v = int(np.argmax(np.linalg.norm(err, axis=1)))
        row = dict(
            color=c,
            component=kind,
            vertex=v,
            max_force_N=float(abs(err).max()),
            max_H_N_per_m=float(abs(errh).max()),
        )
        rows.append(row)
    np.testing.assert_allclose(f, oracle[f"f_{c}"], atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(hv, oracle[f"h_{c}"], atol=5e-3, rtol=1e-5)
print(json.dumps(rows, indent=2))
Path("results/force-comparison.json").write_text(json.dumps(rows, indent=2))
