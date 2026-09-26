#!/usr/bin/env bash
# Read-only hardware counters under the user's existing profiler authorization.
# Run serially with GPU validation/timing; does not change clocks or driver policy.
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
for variant in native ordered fused; do
  pipeline=split
  args=()
  if [[ "$variant" != native ]]; then args+=(--ordered); fi
  if [[ "$variant" == fused ]]; then pipeline=inplace_split; fi
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 1 \
    --metrics smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,lts__t_sectors_op_read.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,gpu__time_duration.sum \
    --clock-control none --cache-control none --force-overwrite \
    --export "results/ncu-inplace-${variant}" \
    .venv/bin/python scripts/profile_inplace.py --pipeline "$pipeline" "${args[@]}" \
    --output "results/inplace-${variant}-source.cu" \
    > "results/ncu-inplace-${variant}.log" 2>&1
  /opt/nvidia/nsight-compute/2025.3.1/ncu --import "results/ncu-inplace-${variant}.ncu-rep" \
    --page raw --csv > "results/ncu-inplace-${variant}.csv"
done
