#!/bin/bash
# start.sh で起動したサーバーだけを止める。usage: scripts/stop.sh 4.1-8b|4.2-8b|4.1-33b
. "$(dirname "$0")/env.sh"
p=$(cat "$LOGS/$1.pid" 2>/dev/null) || { echo "$1 は起動していません"; exit 0; }
[ -d "/proc/$p" ] || { echo "もう止まっています"; exit 0; }
grep -qa vllm "/proc/$p/cmdline" || { echo "PID $p は vLLM ではないので止めません"; exit 1; }
kill -INT -- "-$p"; for i in $(seq 60); do [ -d "/proc/$p" ] || break; sleep 0.5; done
[ -d "/proc/$p" ] && kill -TERM -- "-$p"; sleep 1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
