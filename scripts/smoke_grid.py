import tilelang
import tilelang.language as T
import torch
import json
from pathlib import Path


@tilelang.jit
def make_kernel(n: int, blocks: int = 24, threads: int = 128):
    @T.prim_func
    def main(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.Kernel(blocks, threads=threads) as bx:
            tx = T.get_thread_binding()
            for p in T.serial(4):
                for j in T.serial(T.ceildiv(n, blocks * threads)):
                    i = j * blocks * threads + bx * threads + tx
                    if i < n:
                        B[i] = A[(i + 1) % n] + 1.0
                T.sync_grid()
                for j in T.serial(T.ceildiv(n, blocks * threads)):
                    i = j * blocks * threads + bx * threads + tx
                    if i < n:
                        A[i] = B[i]
                T.sync_grid()

    return main


n = 6603
kernel = make_kernel(n)
a = torch.arange(n, device="cuda", dtype=torch.float32)
b = torch.empty_like(a)
kernel(a, b)
torch.cuda.synchronize()
expected = torch.roll(torch.arange(n, device="cuda", dtype=torch.float32), -4) + 4
assert torch.equal(a, expected)
folder = Path(__file__).resolve().parents[1] / "results/compiler-smoke"
folder.mkdir(parents=True, exist_ok=True)
(folder / "kernel.cu").write_text(kernel.get_kernel_source())
(folder / "result.json").write_text(
    json.dumps(
        dict(
            tilelang=tilelang.__version__,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
            cross_block_sync_exact=True,
        ),
        indent=2,
    )
)
print("GRID SYNC PASS", tilelang.__version__)
