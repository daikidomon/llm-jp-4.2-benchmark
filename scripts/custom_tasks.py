"""NII の評価ツール（swallow-evaluation-instruct）の課題を、解く回数だけ減らして使う。問題文と採点は公式の実装のまま。

    aime26_N2   AIME 2026。公式は1問32回、ここでは2回
    lcb_v6_N1   LiveCodeBench v6 の175問。公式は1問10回、ここでは1回（流すときに --max-samples 60 で60問に絞る）
"""
from copy import deepcopy
from functools import partial

import numpy as np
from lighteval.metrics.metrics import MetricCategory, Metrics, MetricUseCase, SampleLevelMetric
from lighteval.metrics.sample_metric_utils import create_passk_metrics
from lighteval.tasks.swallow.aime import aime_26_swallow
from lighteval.tasks.swallow.lcb_swallow import codegen_metric_passk, lcb_swallow_tasks


def variant(base, name, metric):
    t = deepcopy(base)
    t.name, t.suite, t.metric = name, ["community"], metric
    return t


# 「release_v6」（全期間）ではなく、公式評価と同じ「v6」だけの175問
lcb_v6 = next(t for t in lcb_swallow_tasks if t.name == "lcb:codegeneration_v6")
lcb_pass1 = SampleLevelMetric(
    metric_name="codegen_pass@1:1",
    category=MetricCategory.GENERATIVE_SAMPLING,
    use_case=MetricUseCase.REASONING,
    higher_is_better=True,
    sample_level_fn=partial(codegen_metric_passk, k=1),
    corpus_level_fn=np.mean,
)
aime_pass1 = create_passk_metrics(base_metric=Metrics.expr_gold_metric.value, k_values=[1], num_samples=2)

TASKS_TABLE = [variant(aime_26_swallow, "aime26_N2", aime_pass1), variant(lcb_v6, "lcb_v6_N1", [lcb_pass1])]
