#!/bin/bash
# 測定と同じ設定でモデルを起動する。
# usage: scripts/start.sh 4.1-8b|4.2-8b|4.1-33b [追加の vLLM のオプション...]
#   環境変数: GPUS（既定は 8B が 0、33B が 0,1）, PORT（既定 8100）, DRAFT=0（先読み用モデルを付けない。速さを測るとき）
#
# ベンチマークを流すときは、NII 公式の先読み用モデル（EAGLE-3）を付けて速くする。答えの出方（確率）は変わらない。
# 4.1 の8Bと33Bは、同時に解いている数が減ったら先読みを長くする。考えが止まらない長い回答が多く、時間がかかるため。
set -euo pipefail
. "$(dirname "$0")/env.sh"
k=${1:-}; model "$k"; shift; o=()
case $k in   # 温度などは NII の公式評価と同じ
  4.2-8b)  g='{"temperature":0.8,"top_p":1.0,"top_k":64}'; n=3; b='' ;;
  4.1-8b)  g='{"temperature":0.6,"top_p":0.95}'; n=24; b=',"num_speculative_tokens_per_batch_size":[[1,6,24],[7,12,16],[13,24,10],[25,256,4]]' ;;
  4.1-33b) g='{"temperature":0.6,"top_p":0.95}'; n=16; b=',"num_speculative_tokens_per_batch_size":[[1,5,16],[6,12,8],[13,24,5],[25,256,3]]'
           if [ "${DRAFT:-1}" = 1 ]; then export GPUS=${GPUS:-0,1}; o+=(--tensor-parallel-size 2); fi ;;   # 速さは、8B と同じ1枚で測る
esac
[ "${DRAFT:-1}" = 1 ] && o+=(--speculative-config "{\"method\":\"eagle3\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":$n$b}")
exec bash "$ROOT/scripts/serve.sh" "$k" "$MODEL_DIR" "$NAME" --override-generation-config "$g" "${o[@]}" "$@"
