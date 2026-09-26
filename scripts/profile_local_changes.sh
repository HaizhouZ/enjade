#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
out=results/local-changes-counters
mkdir -p "$out"
for case in split:local incidence:local element_access:local local_staged:material local_staged:finish incidence:prepare; do
 pipeline=${case%:*}; stage=${case#*:}; tag="$pipeline-$stage"
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
  --nvtx --nvtx-include 'local_audit/' --launch-count 1 \
  --section SpeedOfLight --section LaunchStats --section Occupancy \
  --section SchedulerStats --section WarpStateStats --section SourceCounters \
  --section MemoryWorkloadAnalysis_Tables \
  --clock-control none --cache-control none --force-overwrite \
  --export "$out/$tag" .venv/bin/python scripts/profile_local_warps.py \
  --pipeline "$pipeline" --stage "$stage" --worlds 8 --color 0 --output "$out/$tag-source" \
  > "$out/$tag.log" 2>&1
 /opt/nvidia/nsight-compute/2025.3.1/ncu --import "$out/$tag.ncu-rep" \
  --page raw --csv --print-units base > "$out/$tag-raw.csv"
done
