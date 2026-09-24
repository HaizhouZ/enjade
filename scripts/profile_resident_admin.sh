#!/usr/bin/env bash
# Same temporary profiling privilege as the existing authorized counter probes.
# No driver settings are changed; no timing claims use these instrumented runs.
set -eu
cd /home/harper/Documents/vertex_lab
for variant in uncached full sparse; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --target-processes all --kernel-name regex:main_kernel --launch-skip 10 --launch-count 1 \
    --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    --clock-control none --cache-control none \
    --export "results/ncu-resident-memory-${variant}" \
    /home/harper/Documents/vertex_lab/.venv/bin/python scripts/profile_resident.py \
    --plan balanced24 --variant "$variant" > "data/ncu-resident-memory-${variant}.log" 2>&1
done
