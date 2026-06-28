"""学术搜索评估的数据结构定义。

本文件把评估流水线内部使用的固定字段全部封装为 dataclass：
输入样本统一为 EvaluationCase，论文统一为 PaperRef，模型输出统一为
RunResult，打分输出统一为 CaseScore 和 AggregateScore。这样导入 PASA、
Sage、ScholarGym 等不同数据集时，只需要在边界层做字段映射，评估核心
不再依赖各数据集自己的 JSON 字段名。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class PaperRef:
    """一篇论文的规范引用信息。

    参数:
        title: 论文标题。
        authors: 作者字符串；没有则为 None。
        year: 发表年份；无法确定则为 None。
        url: 论文稳定链接；没有则为 None。
        arxiv_id: arXiv ID；没有则为 None。
        doi: DOI；没有则为 None。
    返回值:
        PaperRef 实例，用于 gold papers 和 predicted papers。
    """

    title: str
    authors: Optional[str] = None
    year: Optional[int] = None
    url: Optional[str] = None
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None


@dataclass(frozen=True)
class EvaluationCase:
    """一条搜索评估样本。

    参数:
        case_id: 全局唯一样本 ID。
        source: 数据集来源，例如 pasa_real、pasa_auto、sage。
        query: 需要执行学术搜索的自然语言 query。
        gold_papers: 人工标注或 benchmark 给定的相关论文集合。
        query_date: 搜索时点；用于过滤未来论文，没有则为 None。
        metadata: 非核心辅助信息，例如原始 split、难度分。
    返回值:
        EvaluationCase 实例。
    """

    case_id: str
    source: str
    query: str
    gold_papers: list[PaperRef]
    query_date: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictedPaper:
    """一次系统输出中的候选论文。

    参数:
        paper: 候选论文的规范引用信息。
        rank: 候选论文在输出列表中的 1-based 排名。
        reason: 系统给出的相关性理由；没有则为 None。
    返回值:
        PredictedPaper 实例。
    """

    paper: PaperRef
    rank: int
    reason: Optional[str] = None


@dataclass(frozen=True)
class RunResult:
    """某个系统在单条样本上的搜索输出。

    参数:
        case_id: 对应 EvaluationCase.case_id。
        system: 系统名，例如 baseline_cursor 或 academic_search_tool。
        predicted_papers: 系统返回的候选论文列表。
        raw_response: 原始输出文本；用于 debug，没有则为 None。
        metadata: 运行耗时、模型、token 等辅助信息。
    返回值:
        RunResult 实例。
    """

    case_id: str
    system: str
    predicted_papers: list[PredictedPaper]
    raw_response: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseScore:
    """单条样本的搜索质量指标。

    参数:
        case_id: 样本 ID。
        system: 系统名。
        gold_count: gold 论文数量。
        predicted_count: 去重前预测数量。
        unique_predicted_count: 去重后预测数量。
        recall_at_20: Recall@20。
        recall_at_50: Recall@50。
        precision_at_20: Precision@20。
        f1_at_20: F1@20。
        duplicate_rate: 输出列表中重复论文比例。
        invalid_rate: 缺少 title 且缺少 arxiv_id/doi/url 的无效候选比例。
        matched_gold_keys: 命中的 gold 论文规范 key。
    返回值:
        CaseScore 实例。
    """

    case_id: str
    system: str
    gold_count: int
    predicted_count: int
    unique_predicted_count: int
    recall_at_20: float
    recall_at_50: float
    precision_at_20: float
    f1_at_20: float
    duplicate_rate: float
    invalid_rate: float
    matched_gold_keys: list[str]


@dataclass(frozen=True)
class AggregateScore:
    """一组样本的平均搜索质量指标。

    参数:
        system: 系统名。
        case_count: 纳入统计的样本数。
        mean_recall_at_20: 平均 Recall@20。
        mean_recall_at_50: 平均 Recall@50。
        mean_precision_at_20: 平均 Precision@20。
        mean_f1_at_20: 平均 F1@20。
        mean_duplicate_rate: 平均重复比例。
        mean_invalid_rate: 平均无效候选比例。
    返回值:
        AggregateScore 实例。
    """

    system: str
    case_count: int
    mean_recall_at_20: float
    mean_recall_at_50: float
    mean_precision_at_20: float
    mean_f1_at_20: float
    mean_duplicate_rate: float
    mean_invalid_rate: float
