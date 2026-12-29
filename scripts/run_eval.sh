#!/bin/bash
# NII の評価ツールで、1つのベンチマークを1つのモデルに流す。
# 採点で AI の書いたコードを動かすので、全体を jail.py で囲う（決めた場所以外のファイルと、外部への TCP 接続は使えない）。
# usage: scripts/run_eval.sh 4.1-8b|4.2-8b|4.1-33b 課題 同時に解く数 [lighteval のオプション...]
#   課題: "swallow|jamcqa"  "community|aime26_N2"  "community|lcb_v6_N1"  "swallow|mifeval_ja"
. "$(dirname "$0")/env.sh"
k=$1; T=$2; C=$3; shift 3; model "$k" || exit 1; PORT=${PORT:-8100}
case $k in 4.2*) G="temperature:0.8,top_p:1.0" ;; *) G="temperature:0.6,top_p:0.95" ;; esac   # NII の公式評価と同じ。4.2 の top_k 64 は start.sh で渡している
O=$OUT/le/$NAME; J=$CACHE/work/$k-$PORT; mkdir -p "$O" "$J/home"
for d in datasets modules; do   # 問題は、先に読み込んだもの（prepare_data.py）の写しを使う。種目を同時に始めても壊れないように、写し終わってから名前を付ける
  [ -d "$J/$d" ] || { cp -r "$CACHE/questions/$d" "$J/$d.$$" && mv -T "$J/$d.$$" "$J/$d" 2>/dev/null; rm -rf "$J/$d.$$"; }
done
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1 HF_HUB_CACHE=$HF_HOME/hub HF_DATASETS_CACHE=$J/datasets HF_MODULES_CACHE=$J/modules
export HOME=$J/home TMPDIR=$J LITELLM_CONCURRENT_CALLS=$C LITELLM_LOG=ERROR OPENAI_API_KEY=none
s=$(date +%s)
python3 "$ROOT/scripts/jail.py" --ro /usr /lib /lib64 /bin /etc /proc /sys "$EVAL_ENV" "$UV_PYTHON_INSTALL_DIR" "$TOOLS" "$ROOT/scripts" "$HF_HOME/hub" \
  --rw "$O" "$J" /dev/null /dev/shm /dev/urandom --port "$PORT" -- \
  "$EVAL_ENV/bin/lighteval" endpoint litellm \
  "model=hosted_vllm/$NAME,base_url=http://127.0.0.1:$PORT/v1,api_key=none,generation_parameters={seed:0,$G,reasoning_effort:\"high\"}" "$T|0|0" \
  --use-chat-template --custom-tasks "$ROOT/scripts/custom_tasks.py" --output-dir "$O" --save-details "$@"
r=$?; echo "$k $T 終了コード $r $(($(date +%s) - s))秒"; exit $r
