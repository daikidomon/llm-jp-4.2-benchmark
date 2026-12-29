#!/bin/bash
# 書く速さと、モデルの重みが使う VRAM を測る。3モデルとも GPU 1枚だけで、先読み用モデルは付けず、1つずつ順番に測る。
# usage: scripts/speed.sh [4.1-8b] [4.2-8b] [4.1-33b]        ほかのプログラムが GPU を使っていないときに流す。結果は out/speed/
set -euo pipefail
. "$(dirname "$0")/env.sh"
[ $# -gt 0 ] || set -- 4.1-8b 4.2-8b 4.1-33b
export PORT=${PORT:-8110} GPUS=${GPUS:-0} DRAFT=0; mkdir -p "$OUT/speed"
for k in "$@"; do
  model "$k"; echo "== $k"; bash "$ROOT/scripts/start.sh" "$k"; trap 'bash "$ROOT/scripts/stop.sh" "$k"' EXIT
  sleep 60   # 起動した直後の、裏の準備が落ち着くのを待つ
  "$VLLM_ENV/bin/python" "$ROOT/scripts/speed.py" "$NAME" "$OUT/speed/$k.json" --url "http://127.0.0.1:$PORT"
  grep -ao 'Model loading took [0-9.]* GiB' "$LOGS/$k.log" | tail -1 | tee "$OUT/speed/$k.vram.txt"
  bash "$ROOT/scripts/stop.sh" "$k"; trap - EXIT; sleep 5
done
