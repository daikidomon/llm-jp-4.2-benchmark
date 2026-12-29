#!/bin/bash
# vLLM を起動し、質問を受けられるようになるまで待つ。
# usage: scripts/serve.sh ログの名前 モデルのフォルダ モデルの名前 [vLLM のオプション...]
#   環境変数: GPUS（既定 0）, PORT（既定 8100）
. "$(dirname "$0")/env.sh"
L=$1; D=$2; N=$3; shift 3; PORT=${PORT:-8100}; rm -f "$LOGS/$L.ready"
[ -f "$D/config.json" ] || { echo "モデルがありません: $D（先に scripts/download.sh）"; exit 1; }
curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { echo "ポート $PORT では、もう何かが動いています"; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPUS:-0} HF_HUB_OFFLINE=1 PYTHONPATH=$ROOT/plugins PATH=$VLLM_ENV/bin:$CUDA_HOME/bin:$PATH
s=$(date +%s.%N); echo "CMD vllm serve $N --port $PORT $*" > "$LOGS/$L.log"
# --attention-backend FLASHINFER: vLLM 0.35.0 の標準の部品は CUDA 13.2 向けで、ドライバ 580（CUDA 13.0 まで）では動かないため
setsid nohup vllm serve "$D" --served-model-name "$N" --host 127.0.0.1 --port "$PORT" --trust-remote-code \
  --reasoning-parser llmjp4 --reasoning-parser-plugin llm_jp_vllm.llmjp4 \
  --enable-auto-tool-choice --tool-call-parser llmjp4 --tool-parser-plugin llm_jp_vllm.llmjp4 \
  --attention-backend FLASHINFER "$@" >> "$LOGS/$L.log" 2>&1 < /dev/null &
echo $! > "$LOGS/$L.pid"
while ! curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
  sleep 0.5; kill -0 "$(cat "$LOGS/$L.pid")" 2>/dev/null || { echo "起動に失敗しました。ログ: $LOGS/$L.log"; grep -E "Error|not found|out of memory" "$LOGS/$L.log" | cut -c1-240 | sort -u | tail -5; exit 1; }
done
awk -v a="$(date +%s.%N)" -v b="$s" 'BEGIN { printf "%.1f 秒で起動\n", a - b }' | tee "$LOGS/$L.ready"
