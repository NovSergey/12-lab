#!/usr/bin/env bash
set -euo pipefail
method=${1:?Specify a method name}
shift
[[ "$method" =~ ^[a-zA-Z0-9_]+$ ]] || { echo 'Invalid method name'; exit 1; }
command -v perf >/dev/null || { echo 'perf is not installed; see ../PERF.md'; exit 1; }
python=${PYTHON:-../.venv/bin/python}
mkdir -p results
control_dir=$(mktemp -d)
command_fifo=$control_dir/command
ack_fifo=$control_dir/ack
trap 'rm -f "$command_fifo" "$ack_fifo"; rmdir "$control_dir"' EXIT
mkfifo "$command_fifo" "$ack_fifo"
events=${PERF_EVENTS:-cycles:u,instructions:u}
perf stat -D -1 --control="fifo:$command_fifo,$ack_fifo" \
    -e "$events" -o "results/perf_${method}.txt" -- \
    "$python" run.py --smoke --profile-method "$method" --profile-loops 20 \
    --perf-fifos "$command_fifo" "$ack_fifo" --output "results/perf_${method}.json" "$@"
