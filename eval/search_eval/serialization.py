"""评估 dataclass 与 JSON 对象之间的转换。

本文件集中处理外部 JSON 的宽松解析：runner 输出、benchmark 转换脚本和
手写样例都可以有少量字段名差异，但进入评估核心前会统一成 schema.py 中
定义的数据结构。
"""

from __future__ import annotations

from typing import Any, Optional

from search_eval.schema import EvaluationCase, PaperRef, PredictedPaper, RunResult


def _optional_str(value: Any) -> Optional[str]:
    """把任意值转换为可选字符串。

    参数:
        value: 原始值。
    返回值:
        非空字符串或 None。
    """

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> Optional[int]:
    """把任意值转换为可选整数。

    参数:
        value: 原始值。
    返回值:
        整数或 None。
    """

    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def paper_from_mapping(value: dict[str, Any]) -> PaperRef:
    """从 JSON object 解析论文引用。

    参数:
        value: 包含 title、authors、year、url、arxiv_id、doi 等字段的对象。
    返回值:
        PaperRef 实例。
    """

    title = _optional_str(value.get("title") or value.get("paper_title") or value.get("name")) or ""
    return PaperRef(
        title=title,
        authors=_optional_str(value.get("authors") or value.get("author")),
        year=_optional_int(value.get("year") or value.get("publication_year")),
        url=_optional_str(value.get("url") or value.get("paper_url") or value.get("source_url")),
        arxiv_id=_optional_str(value.get("arxiv_id") or value.get("arxiv") or value.get("arxivId")),
        doi=_optional_str(value.get("doi") or value.get("DOI")),
    )


def case_from_mapping(value: dict[str, Any]) -> EvaluationCase:
    """从 JSON object 解析评估样本。

    参数:
        value: eval case JSON object。
    返回值:
        EvaluationCase 实例。
    """

    raw_gold = value.get("gold_papers") or value.get("answer_papers") or value.get("answers") or []
    if not isinstance(raw_gold, list):
        raise ValueError("gold_papers/answer_papers 必须是数组")

    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    case_id = _optional_str(value.get("id") or value.get("case_id") or value.get("query_id"))
    query = _optional_str(value.get("query") or value.get("question"))
    source = _optional_str(value.get("source"))
    if not case_id or not query or not source:
        raise ValueError("case 必须包含 id/case_id、source、query")

    return EvaluationCase(
        case_id=case_id,
        source=source,
        query=query,
        gold_papers=[paper_from_mapping(item) for item in raw_gold if isinstance(item, dict)],
        query_date=_optional_str(value.get("query_date") or value.get("date")),
        metadata=metadata,
    )


def run_result_from_mapping(value: dict[str, Any]) -> RunResult:
    """从 JSON object 解析系统输出。

    参数:
        value: run result JSON object。
    返回值:
        RunResult 实例。
    """

    raw_predictions = value.get("predicted_papers") or value.get("papers") or value.get("results") or []
    if not isinstance(raw_predictions, list):
        raise ValueError("predicted_papers/papers/results 必须是数组")

    predicted: list[PredictedPaper] = []
    for index, item in enumerate(raw_predictions, start=1):
        if not isinstance(item, dict):
            continue
        paper_source = item.get("paper") if isinstance(item.get("paper"), dict) else item
        predicted.append(
            PredictedPaper(
                paper=paper_from_mapping(paper_source),
                rank=_optional_int(item.get("rank")) or index,
                reason=_optional_str(item.get("reason") or item.get("rationale")),
            )
        )

    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    case_id = _optional_str(value.get("case_id") or value.get("id"))
    system = _optional_str(value.get("system"))
    if not case_id or not system:
        raise ValueError("run result 必须包含 case_id/id 和 system")

    return RunResult(
        case_id=case_id,
        system=system,
        predicted_papers=predicted,
        raw_response=_optional_str(value.get("raw_response")),
        metadata=metadata,
    )
