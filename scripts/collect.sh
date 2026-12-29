#!/bin/bash
# 測定が終わったあとに、1問ごとの表を作って、点数と差を計算する。結果は out/per_question/ に入る。
# usage: scripts/collect.sh [--quick]      --quick は、run_all.sh --quick の結果（out_quick/）
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = --quick ]; then export OUT=${OUT:-$PWD/out}_quick; fi
. scripts/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$CACHE/questions/datasets HF_MODULES_CACHE=$CACHE/questions/modules
"$EVAL_ENV/bin/python" scripts/collect.py "$OUT" "$OUT/per_question"
"$EVAL_ENV/bin/python" scripts/summary.py "$OUT/per_question"
