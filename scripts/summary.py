"""1問ごとの表（per_question）から、点数、95%の範囲、モデル同士の差を計算する。
usage: python scripts/summary.py [表のフォルダ] [書き出し先]
       何も付けなければ、公開している results/per_question を読む（必要なのは numpy だけ）

比べ方（結果を見る前に決めた。PLAN.md の5）
  同じ問題どうしで比べる。問題を乱数で選び直す計算を1万回して、差の95%の範囲が0をまたいだら「差があるとは言えない」とする。
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ("4.1-8b", "4.2-8b", "4.1-33b")
PAIRS = (("4.2-8b", "4.1-8b"), ("4.2-8b", "4.1-33b"), ("4.1-33b", "4.1-8b"))
TASKS = {
    "jamcqa": "知識（JamC-QA）",
    "aime": "数学（AIME 2026）",
    "livecodebench": "プログラミング（LiveCodeBench v6）",
    "mifeval_ja": "指示を守る（M-IFEval-Ja）",
    "bfcl_multi_turn_base": "ツール操作（BFCL V4 multi_turn_base）",
}
# NII の公式評価（考える深さ high）。https://llm-jp.github.io/eval-hub/
# BFCL は、公式が全種目の平均で、ここで測ったのは1種目だけなので、並べない
OFFICIAL = {
    "jamcqa": (51.5, 52.1, 56.8),
    "aime": (54.1, 77.7, 83.6),
    "livecodebench": (35.7, 59.0, 57.1),
    "mifeval_ja": (73.9, 85.4, 80.5),
}
TIMES = 10000


def span(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return round(lo, 1), round(hi, 1), bool(lo > 0 or hi < 0)


def calc(task, rows, rng):
    n, models = len(rows), [m for m in MODELS if f"correct_{m}" in rows[0]]
    col = lambda name: np.array([int(r[name]) for r in rows])
    total, idx = col("total"), rng.integers(0, n, (TIMES, n))
    out, score, boot, ok = {"questions": n}, {}, {}, {m: col(f"correct_{m}") for m in models}
    for m in models:
        score[m] = 100 * ok[m].sum() / total.sum()
        boot[m] = 100 * ok[m][idx].sum(1) / total[idx].sum(1)
        lo, hi, _ = span(boot[m])
        r = out[m] = {"score": round(score[m], 1), "low": lo, "high": hi}
        if task in OFFICIAL:
            answers = col("answers").sum()
            r["official"] = OFFICIAL[task][MODELS.index(m)]
            r["tokens_per_answer"] = round(col(f"tokens_{m}").sum() / answers)
            r["no_answer_percent"] = round(100 * col(f"no_answer_{m}").sum() / answers, 1)
            r["score_if_no_answer_is_wrong"] = round(100 * col(f"answered_correct_{m}").sum() / total.sum(), 1)
        else:   # 1つの手順だけで6万トークンを超えた ＝ 考えが止まらなかった
            r["tokens_per_question"] = round(col(f"tokens_{m}").sum() / n)
            r["endless_questions"] = int((col(f"longest_step_{m}") > 60000).sum())
    for a, b in PAIRS:
        if a in models and b in models:
            lo, hi, clear = span(boot[a] - boot[b])
            out[f"{a} - {b}"] = {
                "diff": round(score[a] - score[b], 1), "low": lo, "high": hi,
                "win": int((ok[a] > ok[b]).sum()), "lose": int((ok[a] < ok[b]).sum()),
                "verdict": "差がある" if clear else "差があるとは言えない",
            }
    return out


def show(title, out):
    print(f"\n{title}　{out['questions']}問")
    for k, r in out.items():
        if k in MODELS:
            more = f"公式 {r['official']}　答えなし {r['no_answer_percent']}%" if "official" in r else f"止まらなかった問題 {r['endless_questions']}"
            print(f"  {k:8s} {r['score']:5.1f}（95%の範囲 {r['low']}〜{r['high']}）　{more}")
        elif k != "questions":
            print(f"  {k:18s} {r['diff']:+.1f}（{r['low']:+.1f}〜{r['high']:+.1f}）　{r['verdict']}")


def table(res):
    """Excel で開ける、1行に1種目の表。"""
    yield ["種目", "問題数"] + [x for m in MODELS for x in (m, f"{m} 公式")] + [x for a, b in PAIRS[:2] for x in (f"{a} − {b}", "95%の範囲 下", "95%の範囲 上", "判定")]
    for task, out in res.items():
        line = [TASKS[task], out["questions"]]
        for m in MODELS:
            line += [out.get(m, {}).get(c, "") for c in ("score", "official")]
        for a, b in PAIRS[:2]:
            line += [out.get(f"{a} - {b}", {}).get(c, "") for c in ("diff", "low", "high", "verdict")]
        yield line


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/results/per_question"
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(src))
    rng, res = np.random.default_rng(0), {}   # 乱数の種を決めてあるので、何度やっても同じ数字になる
    for task, title in TASKS.items():
        path = f"{src}/{task}.csv"
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                res[task] = calc(task, list(csv.DictReader(f)), rng)
            show(title, res[task])
    with open(f"{dst}/summary.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(f"{dst}/summary.csv", "w", newline="", encoding="utf-8-sig") as f:   # BOM を付けて、Excel で文字化けしないようにする
        csv.writer(f, lineterminator="\n").writerows(table(res))


if __name__ == "__main__":
    main()
