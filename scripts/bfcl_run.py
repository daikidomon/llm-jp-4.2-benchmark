"""BFCL V4 の公式評価ツールに、LLM-jp の3つのモデルを足して動かす（評価ツール本体は変更しない）。
usage: bfcl_run.py generate|evaluate モデルの名前 種目 [同時に解く数]        接続先は環境変数 OPENAI_BASE_URL

設定は NII の公式評価に合わせた: function calling モード、考える深さ high。4.2 は temperature 0.8 / top_k 64、4.1 は 0.001。
"""
import json
import os
import sys

from bfcl_eval.constants import model_config as mc
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

TEMPERATURE = {"llm-jp-4.2-8b-thinking": 0.8, "llm-jp-4.1-8b-thinking": 0.001, "llm-jp-4.1-33b-thinking": 0.001}


class LLMjp(OpenAICompletionsHandler):
    def __init__(self, *a, **k):
        # 標準の10分で打ち切ると、長く考えるモデルが不利になる。NII の評価ツールと同じ6,000秒まで待つ
        super().__init__(*a, **k)
        self.client = self.client.with_options(timeout=6000, max_retries=2)

    def _query_FC(self, inference_data):
        messages, tools = inference_data["message"], inference_data["tools"]
        inference_data["inference_input_log"] = {"message": repr(messages), "tools": tools}
        kw = {"messages": messages, "model": self.model_name, "temperature": self.temperature, "reasoning_effort": "high"}
        kw["extra_body"] = {"top_k": 64} if "4.2" in self.model_name else {}
        if tools:
            kw["tools"] = tools
        return self.generate_with_backoff(**kw)

    def _parse_query_response_FC(self, response):
        # 考えた内容も記録に残す（次の入力に使うかどうかは、各モデルのチャットテンプレートが決める）
        out, m = super()._parse_query_response_FC(response), response.choices[0].message
        out["reasoning_content"] = getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None) or ""
        return out


for name in TEMPERATURE:
    mc.MODEL_CONFIG_MAPPING[name] = mc.ModelConfig(
        model_name=name, display_name=name, url="https://huggingface.co/llm-jp/" + name, org="LLM-jp", license="apache-2.0",
        model_handler=LLMjp, input_price=None, output_price=None, is_fc_model=True, underscore_to_dot=True,
    )

if __name__ == "__main__":
    action, name, category = sys.argv[1:4]
    ids = [x for x in os.environ.get("BFCL_IDS", "").split(",") if x]   # 試すときだけ使う。問題の番号を指定する
    args = ["--model", name, "--test-category", category]
    if action == "generate":
        args += ["--num-threads", sys.argv[4], "--temperature", str(TEMPERATURE[name])]
        if ids:
            json.dump({category: ids}, open(os.path.join(os.environ["BFCL_PROJECT_ROOT"], "test_case_ids_to_generate.json"), "w"))
            args.append("--run-ids")
    elif ids:
        args.append("--partial-eval")
    from bfcl_eval.__main__ import cli

    sys.argv = ["bfcl", action, *args]
    cli()
