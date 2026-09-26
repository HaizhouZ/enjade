#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
mkdir -p results/local-warp-audit
for case in 8:0 1:0 8:1 8:7; do
 worlds=${case%:*}
 color=${case#*:}
 name="w${worlds}-c${color}"
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
   --nvtx --nvtx-include 'local_audit/' --launch-count 1 \
   --section SpeedOfLight --section LaunchStats --section Occupancy \
   --section SchedulerStats --section WarpStateStats --section SourceCounters \
   --section InstructionStats --section ComputeWorkloadAnalysis \
   --section MemoryWorkloadAnalysis_Tables --import-source yes \
   --clock-control none --cache-control none --force-overwrite \
   --export "results/local-warp-audit/${name}" \
   .venv/bin/python scripts/profile_local_warps.py --worlds "$worlds" --color "$color" \
   --output "results/local-warp-audit/${name}-source" \
   > "results/local-warp-audit/${name}.log" 2>&1
 /opt/nvidia/nsight-compute/2025.3.1/ncu --import "results/local-warp-audit/${name}.ncu-rep" \
   --page raw --csv --print-units base > "results/local-warp-audit/${name}-raw.csv"
 /opt/nvidia/nsight-compute/2025.3.1/ncu --import "results/local-warp-audit/${name}.ncu-rep" \
   --page details > "results/local-warp-audit/${name}-details.txt"
done
