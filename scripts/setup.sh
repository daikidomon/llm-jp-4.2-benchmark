#!/bin/bash
# モデルを動かす環境と、2つの評価ツールの環境を、このフォルダの中に作る。
# usage: scripts/setup.sh [vllm] [eval] [bfcl]        何も付けなければ全部。必要なもの: git, uv, micromamba, NVIDIA のドライバ（580 以降）
set -euo pipefail
. "$(dirname "$0")/env.sh"
for c in git uv; do command -v $c >/dev/null || { echo "$c がありません。README の「用意するもの」を見てください"; exit 1; }; done
export UV_HTTP_TIMEOUT=900
source_of() { [ -d "$2/.git" ] || git clone -q --filter=blob:none --no-checkout "$1" "$2"; }

# vLLM 0.35.0 と、LLM-jp-4 用の部品（llm-jp-vllm）
setup_vllm() {
  # CUDA 13.0 ツールキット（nvcc）。システムには入れない。もうあるときは CUDA_HOME で場所を指定する
  [ -x "$CUDA_HOME/bin/nvcc" ] || micromamba create -y -p "$CUDA_HOME" -c conda-forge cuda-toolkit=13.0.2
  # 計算の部品を組み立てるときに Python のヘッダーが要るので、uv の Python を使う
  [ -x "$VLLM_ENV/bin/python" ] || uv venv --managed-python --python 3.12 "$VLLM_ENV"
  uv pip install --python "$VLLM_ENV/bin/python" -r "$ROOT/requirements/vllm.lock.txt"
  # llm-jp-vllm 0.1.1 が読み込む関数の置き場所が、vLLM 0.35.0 で変わった。直さないと「No module named 'vllm.entrypoints.chat_utils'」で起動に失敗する
  sed -i 's/^from vllm.entrypoints.chat_utils import make_tool_call_id/from vllm.renderers.chat_utils.tool_call import make_tool_call_id/' \
    "$VLLM_ENV"/lib/python3.12/site-packages/llm_jp_vllm/llmjp4/tool_parser.py
  "$VLLM_ENV/bin/python" -c 'import torch, vllm; print("vLLM", vllm.__version__, "/ torch", torch.__version__, "/ GPU", torch.cuda.device_count(), "枚")'
}

# NII の評価ツール（知識・数学・プログラミング・指示を守る）
setup_eval() {
  source_of "$SWALLOW_REPO" "$TOOLS/swallow"; git -C "$TOOLS/swallow" checkout -q "$SWALLOW_REV"
  (cd "$TOOLS/swallow" && UV_PROJECT_ENVIRONMENT=$EVAL_ENV uv sync --locked --managed-python --extra lighteval)
}

# BFCL の評価ツール（ツール操作）。大きなリポジトリなので、使うフォルダだけ取り出す
setup_bfcl() {
  source_of "$GORILLA_REPO" "$TOOLS/gorilla"; git -C "$TOOLS/gorilla" sparse-checkout set berkeley-function-call-leaderboard
  git -C "$TOOLS/gorilla" checkout -q "$GORILLA_REV"
  [ -x "$BFCL_ENV/bin/python" ] || uv venv --managed-python --python 3.12 "$BFCL_ENV"
  uv pip install --python "$BFCL_ENV/bin/python" -e "$TOOLS/gorilla/berkeley-function-call-leaderboard" -r "$ROOT/requirements/bfcl.lock.txt"
}

[ $# -gt 0 ] || set -- vllm eval bfcl
for x in "$@"; do setup_$x; echo "$x の準備ができました"; done
python3 "$ROOT/scripts/jail.py" --check
