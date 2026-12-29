#!/bin/bash
# 測定と同じ版のモデルと問題を落とす。どれも公開されているので、Hugging Face のトークンは要らない。
# usage: scripts/download.sh [4.1-8b] [4.2-8b] [4.1-33b]        何も付けなければ3つとも（約100GB）
set -euo pipefail
. "$(dirname "$0")/env.sh"
[ $# -gt 0 ] || set -- 4.1-8b 4.2-8b 4.1-33b
for k in "$@"; do
  model "$k"
  "$VLLM_ENV/bin/hf" download "$REPO" --revision "$REV"
  "$VLLM_ENV/bin/hf" download "$DRAFT_REPO" --revision "$DRAFT_REV"
done
# 問題を読み込んで、本番ではインターネットにつながずに使えるようにしておく
HF_DATASETS_CACHE=$CACHE/questions/datasets HF_MODULES_CACHE=$CACHE/questions/modules "$EVAL_ENV/bin/python" "$ROOT/scripts/prepare_data.py"
