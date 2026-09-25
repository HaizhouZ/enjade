#!/usr/bin/env bash
# Serial counter collection under prior authorization; no clock/driver changes.
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
for pipeline in split offsets neighborhood stream; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 2 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis_Tables \
    --section SourceCounters --section Occupancy --section SchedulerStats \
    --clock-control none --cache-control none --force-overwrite \
    --export "results/ncu-pipeline-${pipeline}" \
    .venv/bin/python scripts/profile_runtime_stage.py --stage local --worlds 8 \
    --local-schedule contiguous --pipeline "$pipeline" \
    --output "results/pipeline-source-${pipeline}" \
    > "results/ncu-pipeline-${pipeline}.log" 2>&1
  /opt/nvidia/nsight-compute/2025.3.1/ncu --import "results/ncu-pipeline-${pipeline}.ncu-rep" \
    --page raw --csv > "results/ncu-pipeline-${pipeline}-raw.csv"
done
/opt/nvidia/nsight-compute/2025.3.1/ncu \
  --nvtx --nvtx-include 'profile/' --launch-count 8 \
  --metrics smsp__inst_executed.sum,gpc__cycles_elapsed.avg.per_second,gpu__time_duration.sum \
  --clock-control none --cache-control none --force-overwrite \
  --export results/ncu-pipeline-sweep-issue \
  .venv/bin/python scripts/profile_runtime_stage.py --stage local --worlds 8 \
  --local-schedule contiguous --pipeline offsets --sweep \
  > results/ncu-pipeline-sweep-issue.log 2>&1
/opt/nvidia/nsight-compute/2025.3.1/ncu --import results/ncu-pipeline-sweep-issue.ncu-rep \
  --page raw --csv > results/ncu-pipeline-sweep-issue-raw.csv
