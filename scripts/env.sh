# 置き場所とモデルの設定。各スクリプトの最初で読み込む。変えたいときは、同じ名前の環境変数を先に設定しておく。
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT
export VLLM_ENV=${VLLM_ENV:-$ROOT/env_vllm}       # モデルを動かす環境（vLLM 0.35.0）
export EVAL_ENV=${EVAL_ENV:-$ROOT/env_eval}       # NII の評価ツールの環境
export BFCL_ENV=${BFCL_ENV:-$ROOT/env_bfcl}       # ツール操作（BFCL）の評価ツールの環境
export TOOLS=${TOOLS:-$ROOT/tools}                # 評価ツールのソース
export CUDA_HOME=${CUDA_HOME:-$ROOT/cuda-13.0}    # CUDA ツールキット（nvcc など）
export HF_HOME=${HF_HOME:-$ROOT/hf}               # モデルと問題の保存先
export OUT=${OUT:-$ROOT/out}                      # 測定結果
export LOGS=${LOGS:-$ROOT/logs}                   # vLLM とベンチマークのログ
export CACHE=${CACHE:-$ROOT/cache}                # 読み込んだ問題、計算の部品、作業用のファイル
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ROOT/python}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$CACHE/vllm} FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$CACHE/flashinfer}
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
mkdir -p "$OUT" "$LOGS" "$CACHE"

# 評価ツール。測定に使った版（コミット）
SWALLOW_REPO=https://github.com/llm-jp/swallow-evaluation-instruct SWALLOW_REV=125ba25699f5034259be676d2754799f654c89d4
GORILLA_REPO=https://github.com/ShishirPatil/gorilla               GORILLA_REV=6ea57973c7a6097fd7c5915698c54c17c5b1b6c8

# モデルと、その先読み用モデル（EAGLE-3）。測定に使った版（コミット）
model() {
  local d8=llm-jp/llm-jp-4.2-8b-thinking-eagle3 r8=6d1a847bc2e489b44124a4538b05ac5a072ba093
  case $1 in
    4.1-8b)  NAME=llm-jp-4.1-8b-thinking;  REV=7c19bc90e49b717381e4f474ee95964c05217a28; DRAFT_REPO=$d8; DRAFT_REV=$r8 ;;   # 先読み用は 4.2 と共通
    4.2-8b)  NAME=llm-jp-4.2-8b-thinking;  REV=505077473272386be3de44eea539cb3fbda72dc3; DRAFT_REPO=$d8; DRAFT_REV=$r8 ;;
    4.1-33b) NAME=llm-jp-4.1-33b-thinking; REV=de581ee4353568c480d47129948d1be99f02f4ff
             DRAFT_REPO=llm-jp/llm-jp-4.1-33b-thinking-eagle3; DRAFT_REV=3507a0e146f5b294894cfaad19d912f2f9ba705f ;;
    *) echo "モデルは 4.1-8b / 4.2-8b / 4.1-33b から選んでください" >&2; return 1 ;;
  esac
  REPO=llm-jp/$NAME
  MODEL_DIR=$HF_HOME/hub/models--${REPO/\//--}/snapshots/$REV
  DRAFT_DIR=$HF_HOME/hub/models--${DRAFT_REPO/\//--}/snapshots/$DRAFT_REV
}
