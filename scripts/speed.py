"""起動してある vLLM に1人で話しかけて、書く速さを測る。
usage: speed.py モデルの名前 OUT.json [--url http://127.0.0.1:8100] [--runs 3]

書く速さ ＝ （書いたトークン数 − 1） ÷ （最初の文字から最後の文字までの秒数）。最初の文字が出るまでの待ち時間は含まない。
short は短い質問に答えさせる。solo は、毎回ちょうど1,500トークン書かせる（README の表は、こちらの3回の平均）。
"""
import argparse
import asyncio
import json
import statistics
import time

import aiohttp

QUESTION = "VRAMとメインメモリの違いを、パソコンに詳しくない人にも分かるように、たとえ話を使って400字くらいで説明してください。"


async def ask(session, a, text, max_tokens, ignore_eos=False):
    body = {"model": a.name, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": ignore_eos}
    t0, first, answer, last, usage = time.perf_counter(), None, None, None, None
    async with session.post(a.url + "/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d, now = json.loads(line[6:]), time.perf_counter() - t0
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                think, out = c["delta"].get("reasoning") or c["delta"].get("reasoning_content"), c["delta"].get("content")
                if think or out:
                    first, last = now if first is None else first, now
                if out and answer is None:
                    answer = now
    n = usage["completion_tokens"]
    return {"ttft": first, "tt_answer": answer, "total": last, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": n, "tps": (n - 1) / (last - first)}


def mean(runs, key):
    x = [r[key] for r in runs if r[key] is not None]
    return round(statistics.mean(x), 3) if x else None


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("out")
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    res = {"model": a.name, "date": time.strftime("%F %T"), "question": QUESTION}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), read_bufsize=2**20) as s:
        await ask(s, a, "こんにちは", 32)   # 慣らし
        short = [await ask(s, a, QUESTION, 3000) for _ in range(a.runs)]
        solo = [await ask(s, a, f"（{i}）日本の四季について、くわしく長い文章を書いてください。", 1500, True) for i in range(a.runs)]
    for name, runs in (("short", short), ("solo", solo)):
        res[name] = {"ttft": mean(runs, "ttft"), "tt_answer": mean(runs, "tt_answer"), "tps": mean(runs, "tps"), "runs": runs}
        print(name, {k: v for k, v in res[name].items() if k != "runs"}, [round(r["tps"], 1) for r in runs])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


asyncio.run(main())
