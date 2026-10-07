"""Repeated DAT approach must not round a particle into a rigid support plane."""

import numpy as np
from check_relative_dat import run

floor = np.float32(0.0495)
x = np.array(
    [
        [0.5105, 0.312, floor + 0.005],
        [0.45, 0.28, floor],
        [0.55, 0.28, floor],
        [0.5, 0.38, floor],
    ],
    np.float32,
)
d = np.zeros((4, 3), np.float32)
d[0, 2] = -0.01
for step in range(32):
    traces = run(1, x, d, [[0, 0, 1, 2, 3]])
    x = (x + traces[1][0, :, None] * d).astype(np.float32)
    assert x[0, 2] > floor, (step, x)
clearance = float(x[0, 2] - floor)
assert 4e-7 < clearance < 2e-6, clearance
print("PASS FP32 repeated approach clearance", clearance, "m")
