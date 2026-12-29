#!/bin/bash
# 起動してあるモデルに、5種目を順番に流す。結果は out/ に入る。ログは logs/run_モデル_種目.log。
# usage: scripts/run_all.sh 4.1-8b|4.2-8b|4.1-33b [--quick]      --quick は、動くかどうかを見るために2問ずつ（結果は out_quick/）
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
q=${2:-}; if [ "$q" = --quick ]; then export OUT=${OUT:-$PWD/out}_quick BFCL_IDS=multi_turn_base_139,multi_turn_base_182; m=(--max-samples 2); l=("${m[@]}"); else m=(); l=(--max-samples 60); fi
. scripts/env.sh; k=${1:-}; model "$k" || exit 1
case $k in   # 同時に解く数（知識 数学 プログラミング 指示 ツール）。多すぎると、長い回答で GPU のメモリが埋まって、かえって遅くなる
  4.2-8b) c=(96 24 40 48 40) ;; 4.1-8b) c=(96 12 20 48 48) ;; 4.1-33b) c=(96 16 16 32 24) ;; esac
f=0; go() { n=$1; shift; echo "$(date +%H:%M:%S) $n"; "$@" > "$LOGS/run_${k}_$n.log" 2>&1 || f=1; tail -1 "$LOGS/run_${k}_$n.log"; }
go jamcqa        bash scripts/run_eval.sh "$k" "swallow|jamcqa"      "${c[0]}" ${m[@]+"${m[@]}"}
go bfcl          bash scripts/run_bfcl.sh "$k" "${c[4]}"
go aime          bash scripts/run_eval.sh "$k" "community|aime26_N2" "${c[1]}" ${m[@]+"${m[@]}"}
go livecodebench bash scripts/run_eval.sh "$k" "community|lcb_v6_N1" "${c[2]}" "${l[@]}"
go mifeval_ja    bash scripts/run_eval.sh "$k" "swallow|mifeval_ja"  "${c[3]}" ${m[@]+"${m[@]}"}
exit $f
