"""LLM-jp-4 用の「考えと答えを分ける部品」（llm-jp-vllm の llmjp4）を、vLLM の全部のプロセスで登録する。

vLLM 0.35.0 で GPU を2枚に分けると（--tensor-parallel-size 2）、GPU ごとの子プロセスにこの部品が登録されず、
「Reasoning parser 'llmjp4' not found」で起動に失敗する。どのプロセスでも読まれる general plugin として登録すると動く。
serve.sh がこのフォルダを PYTHONPATH に入れるので、vLLM の環境は変えなくてよい。
"""


def register():
    from vllm.reasoning import ReasoningParserManager

    ReasoningParserManager.import_reasoning_parser("llm_jp_vllm.llmjp4")
