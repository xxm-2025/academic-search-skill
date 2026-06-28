"""搜索质量指标计算。

本文件只评估“搜索是否找到正确论文”，不评估 PDF 下载、分类或 Related Work
写作质量。核心指标是 Recall@20、Recall@50、Precision@20、F1@20、重复率
和无效论文比例。
"""

from __future__ import annotations

from collections.abc import Iterable
from statistics import mean

from search_eval.normalize import is_valid_paper_ref, paper_key, paper_keys
from search_eval.schema import AggregateScore, CaseScore, EvaluationCase, PredictedPaper, RunResult


def _unique_ranked_keys(predicted_papers: Iterable[PredictedPaper]) -> list[str]:
    """按输出顺序生成去重后的论文 key。

    参数:
        predicted_papers: 系统输出论文列表。
    返回值:
        去重后的论文 key 列表。
    """

    seen: set[str] = set()
    keys: list[str] = []
    for predicted in sorted(predicted_papers, key=lambda item: item.rank):
        key = paper_key(predicted.paper)
        if key is None or key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def _safe_ratio(numerator: float, denominator: float) -> float:
    """安全除法。

    参数:
        numerator: 分子。
        denominator: 分母。
    返回值:
        denominator 为 0 时返回 0.0，否则返回除法结果。
    """

    if denominator == 0:
        return 0.0
    return numerator / denominator


def score_case(case: EvaluationCase, result: RunResult) -> CaseScore:
    """计算单条样本指标。

    参数:
        case: gold evaluation case。
        result: 某个系统的输出。
    返回值:
        CaseScore 实例。
    """

    gold_key_groups = [key_group for key_group in (paper_keys(paper) for paper in case.gold_papers) if key_group]
    gold_keys = {key for key_group in gold_key_groups for key in key_group}
    ranked_keys = _unique_ranked_keys(result.predicted_papers)
    top_20 = ranked_keys[:20]
    top_50 = ranked_keys[:50]

    top_20_key_groups = [paper_keys(predicted.paper) for predicted in sorted(result.predicted_papers, key=lambda item: item.rank)[:20]]
    top_50_key_groups = [paper_keys(predicted.paper) for predicted in sorted(result.predicted_papers, key=lambda item: item.rank)[:50]]
    matched_at_20 = match_gold_keys(gold_key_groups, top_20_key_groups)
    matched_at_50 = match_gold_keys(gold_key_groups, top_50_key_groups)
    precision_at_20 = _safe_ratio(len(matched_at_20), min(20, len(top_20)))
    recall_at_20 = _safe_ratio(len(matched_at_20), len(gold_key_groups))
    recall_at_50 = _safe_ratio(len(matched_at_50), len(gold_key_groups))
    f1_at_20 = _safe_ratio(2 * precision_at_20 * recall_at_20, precision_at_20 + recall_at_20)

    raw_count = len(result.predicted_papers)
    unique_count = len(ranked_keys)
    duplicate_rate = _safe_ratio(raw_count - unique_count, raw_count)
    invalid_count = sum(1 for predicted in result.predicted_papers if not is_valid_paper_ref(predicted.paper))
    invalid_rate = _safe_ratio(invalid_count, raw_count)

    return CaseScore(
        case_id=case.case_id,
        system=result.system,
        gold_count=len(gold_key_groups),
        predicted_count=raw_count,
        unique_predicted_count=unique_count,
        recall_at_20=recall_at_20,
        recall_at_50=recall_at_50,
        precision_at_20=precision_at_20,
        f1_at_20=f1_at_20,
        duplicate_rate=duplicate_rate,
        invalid_rate=invalid_rate,
        matched_gold_keys=sorted(matched_at_50),
    )


def match_gold_keys(gold_key_groups: list[set[str]], predicted_key_groups: list[set[str]]) -> set[str]:
    """按任一 key 相交判断 gold 是否命中。

    参数:
        gold_key_groups: 每篇 gold 论文的所有可用 key。
        predicted_key_groups: 每篇预测论文的所有可用 key。
    返回值:
        被命中的 gold 论文代表 key 集合。
    """

    matched: set[str] = set()
    for gold_keys in gold_key_groups:
        if not gold_keys:
            continue
        if any(gold_keys & predicted_keys for predicted_keys in predicted_key_groups):
            matched.add(sorted(gold_keys)[0])
    return matched


def aggregate_scores(scores: list[CaseScore], system: str) -> AggregateScore:
    """聚合一组样本指标。

    参数:
        scores: 单条样本分数列表。
        system: 系统名。
    返回值:
        AggregateScore 实例。
    """

    if not scores:
        return AggregateScore(
            system=system,
            case_count=0,
            mean_recall_at_20=0.0,
            mean_recall_at_50=0.0,
            mean_precision_at_20=0.0,
            mean_f1_at_20=0.0,
            mean_duplicate_rate=0.0,
            mean_invalid_rate=0.0,
        )

    return AggregateScore(
        system=system,
        case_count=len(scores),
        mean_recall_at_20=mean(score.recall_at_20 for score in scores),
        mean_recall_at_50=mean(score.recall_at_50 for score in scores),
        mean_precision_at_20=mean(score.precision_at_20 for score in scores),
        mean_f1_at_20=mean(score.f1_at_20 for score in scores),
        mean_duplicate_rate=mean(score.duplicate_rate for score in scores),
        mean_invalid_rate=mean(score.invalid_rate for score in scores),
    )
