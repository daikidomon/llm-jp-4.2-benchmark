"""評価ツールが保存した1問ごとの明細から、点数の計算に使う数字だけを取り出して、表（CSV）にする。
問題文とモデルの答えは入れない（AIME は非営利に限る条件で、LiveCodeBench は配ってよい条件がはっきりしないため）。

usage: env_eval/bin/python scripts/collect.py [測定結果のフォルダ] [書き出し先]        既定は out と out/per_question
先に . scripts/env.sh をしておくか、collect.sh から呼ぶ。
"""
import ast
import csv
import glob
import json
import os
import sys

import datasets
import numpy as np
import pyarrow.parquet as pq

from prepare_data import DATA

MODELS = {"4.1-8b": "llm-jp-4.1-8b-thinking", "4.2-8b": "llm-jp-4.2-8b-thinking", "4.1-33b": "llm-jp-4.1-33b-thinking"}
TASKS = {"jamcqa": "swallow|jamcqa|0", "aime": "community|aime26_N2|0", "livecodebench": "community|lcb_v6_N1|0", "mifeval_ja": "swallow|mifeval_ja|0"}
squash = lambda s: "".join(str(s).split())


def as_dict(x):
    return x if isinstance(x, dict) else ast.literal_eval(x) if x else {}


def question_ids():
    """モデルに渡した文章から、元のデータの問題番号を引くための関数を、種目ごとに作る。"""
    d = {name: datasets.load_dataset(repo, conf, revision=rev, **({"trust_remote_code": True} if "code_generation" in repo else {}))
         for name, (repo, conf, rev) in zip(("jamcqa", "aime", "mifeval_ja", "livecodebench"), DATA)}

    # JamC-QA は、評価ツールが選択肢の順番を入れ替えている。問題文と、選択肢の集まりで引き当てる
    quiz = {}
    for r in d["jamcqa"]["test"]:
        quiz.setdefault(squash(r["question"]), []).append((r["qid"], r["category"], [squash(r[f"choice{i}"]) for i in range(4)]))

    def jamcqa(text):
        t = squash(text.split("\n\n", 1)[1])
        hit = {(qid, cat) for i in range(len(t)) if t.startswith("A)", i) for qid, cat, choices in quiz.get(t[:i], []) if all(c in t[i:] for c in choices)}
        assert len(hit) == 1, (text, hit)
        return hit.pop()

    def by_text(rows, key, body):
        table = [(str(r[key]), squash(r[body])) for r in rows]

        def find(text):
            t = squash(text)
            hit = [(k, b) for k, b in table if b in t]
            assert hit, text[:200]
            return (max(hit, key=lambda x: len(x[1]))[0],)
        return find

    return {"jamcqa": jamcqa, "aime": by_text(d["aime"]["train"], "problem_idx", "problem"),
            "livecodebench": by_text(d["livecodebench"]["test"], "question_id", "question_content"), "mifeval_ja": by_text(d["mifeval_ja"]["test"], "key", "prompt")}


def details(out, name, task):
    """1つのモデル・1つの種目の明細。何回か流したときは、問題数が一番多いもの（同じなら新しいもの）を使う。"""
    fs = sorted(glob.glob(glob.escape(f"{out}/le/{name}/details/hosted_vllm/{name}/") + "*/" + glob.escape(f"details_{task}_") + "*.parquet"))
    return pq.read_table(max(fs, key=lambda f: (pq.read_metadata(f).num_rows, f))).to_pylist() if fs else None


def row(task, r):
    """(正解した数, 数えた数, 答えを返して正解した数, トークン数の合計, 答えた回数, 上限まで考えて答えが出なかった回数)

    答えが空のとき、公式ツールは、考えた途中の文章から答えを探す。答えを返していないのに正解になることがあるので、別に数えておく。
    """
    limit = [x == "length" for x in r["finish_reason"]]
    tokens, m, k = [int(x) for x in r["output_token_count"]], as_dict(r["metrics"]), len(limit)
    if task == "mifeval_ja":   # 1問に指示がいくつか入っていて、守れた指示の数を数える
        ok = [bool(x) for x in np.atleast_1d(m["inst_level_strict_acc"])]
        return sum(ok), len(ok), 0 if limit[0] else sum(ok), sum(tokens), k, sum(limit)
    score = float(next(v for n, v in m.items() if n == "extractive_match" or "pass@1" in n))
    ok = round(score * k)
    if k == 1 or not any(limit):
        done = 0 if any(limit) else ok
    else:   # AIME は2回ずつ。何回目が正解だったかを、評価ツールが取り出した答えから調べる
        gold, got = str(r["gold"][0]).strip(), [str(x) for x in as_dict(r["specifics"]).get("extracted_predictions", [])]
        if len(got) == 2 * k:
            each = [gold in got[2 * i:2 * i + 2] for i in range(k)]
        else:
            assert all(limit), r["specifics"]
            each = [True] * ok + [False] * (k - ok)
        assert sum(each) == ok, (each, ok)
        done = sum(a and not b for a, b in zip(each, limit))
    return ok, k, done, sum(tokens), k, sum(limit)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    print(path, len(rows), "問")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUT", "out")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(out, "per_question")
    os.makedirs(dst, exist_ok=True)
    ids = question_ids()
    for task, full in TASKS.items():
        d = {k: details(out, name, full) for k, name in MODELS.items()}
        d = {k: {r["example"]: row(task, r) for r in rows} for k, rows in d.items() if rows}
        if not d:
            continue
        texts = sorted(next(iter(d.values())))   # 行の順番は、95%の範囲の計算（乱数で問題を選び直す）を同じ数字で再現するために決めてある
        assert all(sorted(x) == texts for x in d.values()), f"{task}: モデルごとに問題が違う"
        head = ["id"] + (["category"] if task == "jamcqa" else []) + ["total", "answers"]
        rows = [[*ids[task](t), *(next(iter(d.values()))[t][i] for i in (1, 4))] for t in texts]
        for k, x in d.items():
            head += [f"{c}_{k}" for c in ("correct", "answered_correct", "tokens", "no_answer")]
            for line, t in zip(rows, texts):
                line += [x[t][i] for i in (0, 2, 3, 5)]
        assert len({r[0] for r in rows}) == len(rows), f"{task}: 問題番号が重なっている"
        write(f"{dst}/{task}.csv", head, rows)

    d = {}
    for k, name in MODELS.items():   # ツール操作（BFCL）は、採点の記録が別の形
        base = f"{out}/bfcl/{name}/%s/{name}/multi_turn/BFCL_v4_multi_turn_base_%s.json"
        if not os.path.exists(base % ("score", "score")):
            continue
        wrong = {x["id"] for x in map(json.loads, list(open(base % ("score", "score")))[1:]) if not x.get("valid", False)}
        d[k] = {}
        for x in map(json.loads, open(base % ("result", "result"))):
            t = [int(n) for turn in x["output_token_count"] for n in (turn if isinstance(turn, list) else [turn])]
            d[k][x["id"]] = (int(x["id"] not in wrong), len(t), sum(t), max(t))
    if d:
        names = sorted(next(iter(d.values())))
        assert all(sorted(x) == names for x in d.values()), "bfcl: モデルごとに問題が違う"
        head, rows = ["id", "total"], [[i, 1] for i in names]
        for k, x in d.items():
            head += [f"{c}_{k}" for c in ("correct", "steps", "tokens", "longest_step")]
            for line in rows:
                line += x[line[0]]
        write(f"{dst}/bfcl_multi_turn_base.csv", head, rows)


if __name__ == "__main__":
    main()
