#!/usr/bin/env bash
# Append one CSV line with the shared GPU's state (co-tenant load) under a label.
# Usage: gpu_state.sh <label>   -> label,timestamp,util%,mem_used_MiB,mem_total_MiB,n_procs
label=${1:-snapshot}
q=$(nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | head -1)
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "$label,$q,$n"
