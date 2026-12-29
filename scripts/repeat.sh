#!/bin/bash
# 起動してあるモデルに、同じ問題を何回も聞く。usage: scripts/repeat.sh 4.1-8b|4.2-8b|4.1-33b jamcqa|mifeval_ja 回数 問題番号 [問題番号…]
# 例: scripts/repeat.sh 4.2-8b jamcqa 20 jamcqa-test-culture-00067
set -euo pipefail
. "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=$CACHE/questions/datasets HF_MODULES_CACHE=$CACHE/questions/modules
"$EVAL_ENV/bin/python" "$ROOT/scripts/repeat.py" "$@"
