"""同じ問題を、乱数の種だけ変えて何回も聞き、正解した回数と、答えが出なかった回数を数える。
1回だけの結果を見て「このモデルだけが解けた」と言わないための確認。モデルに渡す文章は、評価ツールが送ったものをそのまま使う。

usage: repeat.sh 4.1-8b|4.2-8b|4.1-33b jamcqa|mifeval_ja 回数 問題番号 [問題番号…]
       先に、その種目を run_all.sh か run_eval.sh で流しておく（どのモデルでもよい）。結果は out/repeat/ に入る
"""
import asyncio
import csv
import os
import re
import sys
from types import SimpleNamespace

import aiohttp
from collect import MODELS, TASKS, as_dict, details, question_ids

SAMPLING = {"4.2-8b": {"temperature": 0.8, "top_p": 1.0, "top_k": 64}, "4.1-8b": {"temperature": 0.6, "top_p": 0.95}, "4.1-33b": {"temperature": 0.6, "top_p": 0.95}}


def judge(task, row, text):
    """合格なら True。M-IFEval-Ja は公式の採点コードで判定し、1問の中の指示が全部守れていたら合格とする。"""
    if task == "jamcqa":
        a = re.findall(r"回答[:：]\s*\$?([A-D])", text)
        return bool(a) and a[-1] == row["gold"][0]
    from lighteval.tasks.swallow.mifeval_ja.main import mifeval_ja_metric

    s = as_dict(row["specifics"])
    s = {"instructions_id_list": s["instructions_id_list"], "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in s["kwargs"]]}
    return bool(text) and all(mifeval_ja_metric([text], SimpleNamespace(specific=s, query=row["example"]))["inst_level_strict_acc"])


async def main():
    model, task, times, want = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    out, url, limit = os.environ["OUT"], f"http://127.0.0.1:{os.environ.get('PORT', 8100)}/v1/chat/completions", asyncio.Semaphore(24)
    rows = next(r for r in (details(out, n, TASKS[task]) for n in MODELS.values()) if r)
    find = question_ids()[task]
    rows = {i: r for r in rows if (i := find(r["example"])[0]) in want}
    assert len(rows) == len(want), f"見つからない問題番号: {set(want) - set(rows)}"
    done = []

    async def one(session, i, seed):
        body = {"model": MODELS[model], "messages": [{"role": "user", "content": rows[i]["example"]}], "reasoning_effort": "high", "seed": seed, **SAMPLING[model]}
        async with limit, session.post(url, json=body) as r:
            r.raise_for_status()
            d = await r.json()
        c = d["choices"][0]
        done.append([task, i, model, seed, int(judge(task, rows[i], c["message"].get("content") or "")), d["usage"]["completion_tokens"], int(c["finish_reason"] == "length")])

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6000)) as s:
        await asyncio.gather(*(one(s, i, seed) for seed in range(times) for i in want))
    os.makedirs(f"{out}/repeat", exist_ok=True)
    with open(f"{out}/repeat/{task}_{model}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task", "id", "model", "seed", "correct", "tokens", "no_answer"])
        w.writerows(sorted(done, key=lambda r: (want.index(r[1]), r[3])))
    for i in want:
        x = [r for r in done if r[1] == i]
        print(f"{task} {i} {model}  正解 {sum(r[4] for r in x)}/{len(x)}　答えなし {sum(r[6] for r in x)}")


asyncio.run(main())
