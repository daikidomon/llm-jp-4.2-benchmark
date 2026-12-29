#!/bin/bash
# BFCL V4 の公式評価ツールで、ツール操作の基本の1種目（multi_turn_base、200問）を解かせて採点する。
# モデルが動かす道具（ファイル操作などの模擬の環境）も、jail.py で囲う。途中で止めても、続きから始まる。
# usage: scripts/run_bfcl.sh 4.1-8b|4.2-8b|4.1-33b 同時に解く数          BFCL_IDS="multi_turn_base_0,…" を付けると、その問題だけ
. "$(dirname "$0")/env.sh"
k=$1; C=$2; model "$k" || exit 1; PORT=${PORT:-8100}; O=$OUT/bfcl/$NAME; J=$CACHE/work/bfcl-$k-$PORT; mkdir -p "$O" "$J"
export BFCL_PROJECT_ROOT=$O OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=none HOME=$J TMPDIR=$J HF_HUB_OFFLINE=1
run() {
  python3 "$ROOT/scripts/jail.py" --ro /usr /lib /lib64 /bin /etc /proc /sys "$BFCL_ENV" "$UV_PYTHON_INSTALL_DIR" "$TOOLS" "$ROOT/scripts" \
    --rw "$O" "$J" /dev/null /dev/shm /dev/urandom --port "$PORT" -- "$BFCL_ENV/bin/python" "$ROOT/scripts/bfcl_run.py" "$@"
}
s=$(date +%s); run generate "$NAME" multi_turn_base "$C" && run evaluate "$NAME" multi_turn_base
r=$?; echo "$k BFCL multi_turn_base 終了コード $r $(($(date +%s) - s))秒"; exit $r
