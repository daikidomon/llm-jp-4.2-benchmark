# LLM-jp-4.2 と前の世代を、一般的なベンチマークで比べる

国産LLM「LLM-jp-4.2」の8Bモデルを、前の世代の LLM-jp-4.1（8Bと33B）と、手元の GPU マシンで比べた検証の記録です。
自作の問題は使わず、公開されているベンチマーク5種を、国立情報学研究所（NII）が公開している評価ツールなどで測りました。

- **結果**：下の表と、[results/](results)（1問ごとの正誤つき）
- **計画と記録**：結果を見る前に決めた条件と判定のルール、途中で変えたこと → [PLAN.md](PLAN.md)
- **スクリプト**：環境づくり、測定、集計 → [scripts/](scripts)

個人が行った検証です。NII や LLM-jp の公式のものではありません。

## 結果（2026年12月29日に測定、vLLM 0.35.0）

かっこの中は、[NII の公式の点数](https://llm-jp.github.io/eval-hub/)です。公式の点数がある4種目は、3モデルとも、公式の点数がこちらの測定の95%の範囲に入りました。

| | 4.1 8B | **4.2 8B** | 4.1 33B | 4.2 8B − 4.1 8B | 4.2 8B − 4.1 33B |
|---|---|---|---|---|---|
| 知識（JamC-QA） | 51.7（51.5） | **52.4**（52.1） | 57.0（56.8） | +0.7　差があるとは言えない | −4.6　**33Bが上** |
| 数学（AIME 2026） | 55.0（54.1） | **75.0**（77.7） | 81.7（83.6） | +20.0　**4.2が上** | −6.7　差があるとは言えない |
| プログラミング（LiveCodeBench v6） | 31.7（35.7） | **61.7**（59.0） | 63.3（57.1） | +30.0　**4.2が上** | −1.7　差があるとは言えない |
| 指示を守る（M-IFEval-Ja） | 73.0（73.9） | **83.6**（85.4） | 78.3（80.5） | +10.6　**4.2が上** | +5.3　**4.2が上** |
| ツール操作（BFCL V4 の基本の1種目） | 54.0 | **59.0** | 61.0 | +5.0　差があるとは言えない | −2.0　差があるとは言えない |

「差があるとは言えない」は、同じ問題どうしで比べた差の95%の範囲が、0をまたいだものです（範囲は [summary.csv](results/summary.csv)）。

- **同じ大きさの8Bどうし**では、数学・プログラミング・指示を守る力が、はっきり上がりました。
- **前の世代の33B**とは、1勝1敗3引き分けでした。「勝った」というより「並んだ」です。数学は、公式の点数でも33Bが約6点上なので、33Bが少し上と見ておくのがよさそうです。

### 考えが止まらず、答えが出なかった割合

上限の65,536トークンまで考えても、答えが出なかった割合です。4.2 では、ほとんどなくなりました。

| | 4.1 8B | **4.2 8B** | 4.1 33B |
|---|---|---|---|
| 知識 | 0.7% | **0.0%** | 0.2% |
| 数学 | 30.0% | **0.0%** | 5.0% |
| プログラミング | 40.0% | **0.0%** | 20.0% |
| 指示を守る | 11.6% | **0.6%** | 6.4% |

### 速さと VRAM

GPU 1枚を1人で使い、先読み用のモデルなしで測りました（1,500トークン × 3回の平均）。

| | 4.1 8B | **4.2 8B** | 4.1 33B |
|---|---|---|---|
| 書く速さ | 89.4トークン/秒 | **89.2トークン/秒** | 21.1トークン/秒 |
| モデルの重みが使う VRAM | 16.0GiB | **16.0GiB** | 61.9GiB |

### 数字を見るときの注意

- **公式より回数を減らしています。** 数学は30問を2回ずつ（公式は32回ずつ）、プログラミングは175問のうち60問を1回（公式は175問を10回）です。点数には、数点から十数点の幅があります。
- **ツール操作は1種目だけです。** BFCL V4 の `multi_turn_base` だけなので、公式の総合点とは比べられません。
- **答えが出なかった回答も、公式ツールの決まりのまま採点しています。** 公式ツールは、答えが空だと、考えた途中の文章から答えを探します。全部不正解にすると、4.1 の8Bは数学が55.0から50.0に、指示を守る力が73.0から70.4に下がります。4.2 の8Bは変わりません。
- **数学とプログラミングは、まっさらな試験ではありません。** NII が、4.2 の訓練中の進み具合の確認に使っています（[技術ブログ](https://llmc.nii.ac.jp/llm-jp/blog/llm-jp-4-2-8b/)）。
- **1問だけの結果では比べられません。** 同じ問題を20回聞き直すと、1回目と逆の結果になるものが多くありました（[結果](results/README.md#20回の聞き直し)）。
- **測っていないもの**：SWE-bench、Terminal-Bench（公式で一番伸びた種目。Docker が必要）、GPQA（利用条件への同意が必要）、小さく圧縮した版。

## 計算だけを確かめる

GPU がなくても、公開している1問ごとの表から、上の点数と差を計算し直せます。

```bash
uv run --no-project --with numpy python scripts/summary.py
```

## 最初から測り直す

### 用意するもの

- Linux（カーネル 6.7 以降）。AI が書いたコードを囲うのに、Landlock という仕組みを使うためです
- NVIDIA のドライバ 580 以降。入れ方は [local-llm-192gb の手順書](https://github.com/daikidomon/local-llm-192gb/blob/main/SETUP.md)にあります
- GPU。測定では96GB のものを、8Bに1枚、33Bに2枚使いました
- 空き容量は約150GB（3モデルと問題で約100GB、環境で約30GB）
- [uv](https://docs.astral.sh/uv/getting-started/installation/)、[micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)、git

どのモデルも問題も公開されているので、Hugging Face のトークンは要りません。

### 流す

```bash
scripts/setup.sh                    # 環境を3つ、このフォルダの中に作る
scripts/download.sh 4.2-8b          # モデルと問題を落とす（4.1-8b / 4.2-8b / 4.1-33b）
scripts/start.sh 4.2-8b             # 起動。最初の1回は、計算の部品を組み立てるので約2分かかる
scripts/run_all.sh 4.2-8b --quick   # 2問ずつ流して、動くかどうかを見る
scripts/run_all.sh 4.2-8b           # 5種目の本番
scripts/stop.sh 4.2-8b
scripts/collect.sh                  # 1問ごとの表を作って、点数と差を計算する。結果は out/per_question/
```

お試し（`--quick`）は、4.2 の8Bで約11分、4.1 の8Bで約25分です。
本番にかかった時間は、4.2 の8Bが約2時間10分、4.1 の8Bが約4時間半（種目ごとの時間の合計）、33Bが約3時間（2枚で、種目を重ねて流したとき）でした。
4.1 が長いのは、考えが止まらない回答が多いためです。

GPU が2枚あれば、8Bを2つ同時に流せます。

```bash
GPUS=1 PORT=8200 scripts/start.sh 4.1-8b
PORT=8200 scripts/run_all.sh 4.1-8b
```

速さの測定と、同じ問題の聞き直しは別に流します。

```bash
scripts/speed.sh                                              # 3モデルを1つずつ起動して測る。GPU が空いているときに
scripts/repeat.sh 4.2-8b jamcqa 20 jamcqa-test-culture-00077  # 起動してあるモデルに、同じ問題を20回聞く
```

### スクリプト

| ファイル | すること |
|---|---|
| `setup.sh` / `download.sh` / `prepare_data.py` | 環境を作る / 測定と同じ版のモデルと問題を落とす / 問題を読み込んでおく |
| `start.sh` / `serve.sh` / `stop.sh` | 測定と同じ設定で起動する / vLLM を起動して待つ / 止める |
| `run_all.sh` | 5種目を順番に流す |
| `run_eval.sh` / `custom_tasks.py` | NII の評価ツールで1種目を流す / 数学とプログラミングの回数を減らす設定 |
| `run_bfcl.sh` / `bfcl_run.py` | BFCL の評価ツールで、ツール操作を流す |
| `jail.py` | AI が書いたコードを動かすときの囲い。決めた場所以外のファイルと、外部への TCP 接続を使えなくする |
| `collect.sh` / `collect.py` / `summary.py` | 1問ごとの表を作る / 点数、95%の範囲、差を計算する |
| `speed.sh` / `speed.py` | 書く速さと VRAM を測る |
| `repeat.sh` / `repeat.py` | 同じ問題を何回も聞いて、正解の回数を数える |
| `env.sh` | 置き場所と、使った版の設定。モデルの保存先は `HF_HOME` で変えられる |

測定に使ったスクリプトから、置き場所の指定と、流す順番のまとめ方を書き直したものです。問題、採点、モデルの設定は変えていません。
`jail.py` は管理者権限も Docker も要りませんが、完全な隔離ではありません。止めないものは、ファイルの先頭に書いてあります。

## 測定した環境

| | |
|---|---|
| GPU | RTX PRO 6000 Blackwell Max-Q Workstation Edition（96GB、300W）× 2 |
| CPU / メインメモリ | Ryzen Threadripper PRO 9955WX / 128GB |
| OS | Ubuntu 24.04、カーネル 6.8 |
| ドライバ / CUDA ツールキット | 580.196.07 / 13.0 |
| vLLM / PyTorch | 0.35.0 / 2.14.0（cu130）。全部の版は [requirements/](requirements) |
| 評価ツール | swallow-evaluation-instruct 125ba25、BFCL 6ea5797 |

モデルと問題の版（コミット）は、[scripts/env.sh](scripts/env.sh) と [scripts/prepare_data.py](scripts/prepare_data.py) にあります。

## 使わせてもらったもの

- モデル：[LLM-jp-4.2 8B](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking)、[LLM-jp-4.1 8B](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking)、[LLM-jp-4.1 33B](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking)（NII 大規模言語モデル研究開発センター）
- 評価ツール：[swallow-evaluation-instruct](https://github.com/llm-jp/swallow-evaluation-instruct)、[BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
- ベンチマーク：[JamC-QA](https://huggingface.co/datasets/sbintuitions/JamC-QA)（SB Intuitions、CC BY-SA 4.0）、[AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026)（MathArena）、[LiveCodeBench](https://livecodebench.github.io/)、[M-IFEval-Ja](https://huggingface.co/datasets/tokyotech-llm/M-IFEval-Ja)（Apache 2.0）、[BFCL V4](https://gorilla.cs.berkeley.edu/leaderboard.html)（Apache 2.0）

AIME 2026 は非営利に限る条件（CC BY-NC-SA 4.0）で、LiveCodeBench は配ってよい条件がはっきりしないので、問題文はこのリポジトリに入れていません。

## ライセンス

このリポジトリは [MIT ライセンス](LICENSE)です。著作権表示とライセンスの文を残せば、仕事でも自由に使えます。ただし、次のものは別です。

- [results/README.md](results/README.md) で引用した JamC-QA の問題文4つは、元のデータと同じ CC BY-SA 4.0 です。
- `scripts/custom_tasks.py` と `scripts/bfcl_run.py` には、呼び出す評価ツールのコードに合わせて書いた部分が数行あります。元のライセンスは、[swallow-evaluation-instruct が MIT](https://github.com/llm-jp/swallow-evaluation-instruct/blob/main/LICENSE)、[BFCL が Apache 2.0](https://github.com/ShishirPatil/gorilla/blob/main/LICENSE) です。
- モデル、評価ツール、ベンチマークは、このリポジトリに入っていません。スクリプトが配布元から落とすので、それぞれの利用条件に従ってください（AIME 2026 は非営利に限る、など）。
