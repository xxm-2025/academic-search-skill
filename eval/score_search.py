"""计算学术搜索评估指标。

输入是统一格式的 eval cases JSONL 和某个系统的 predictions JSONL。脚本按
case_id 对齐 gold 与预测，输出 per-case 分数、aggregate JSON 和 Markdown
摘要。它只关心搜索质量，不评估 PDF 下载、分类或 Related Work 写作。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from search_eval.jsonl import read_jsonl, write_json, write_jsonl
from search_eval.metrics import aggregate_scores, score_case
from search_eval.serialization import case_from_mapping, run_result_from_mapping


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含 cases、predictions、output_dir。
    """

    parser = argparse.ArgumentParser(description="计算搜索质量指标")
    parser.add_argument("--cases", required=True, type=Path, help="统一格式 eval cases JSONL")
    parser.add_argument("--predictions", required=True, type=Path, help="系统输出 JSONL")
    parser.add_argument("--output-dir", required=True, type=Path, help="报告输出目录")
    return parser.parse_args()


def write_markdown_report(output_path: Path, aggregate: object) -> None:
    """写出 Markdown 摘要。

    参数:
        output_path: Markdown 输出路径。
        aggregate: AggregateScore 实例。
    返回值:
        None。
    """

    data = asdict(aggregate)
    lines = [
        "# Search Evaluation Report",
        "",
        f"- system: `{data['system']}`",
        f"- cases: `{data['case_count']}`",
        f"- mean Recall@20: `{data['mean_recall_at_20']:.4f}`",
        f"- mean Recall@50: `{data['mean_recall_at_50']:.4f}`",
        f"- mean Precision@20: `{data['mean_precision_at_20']:.4f}`",
        f"- mean F1@20: `{data['mean_f1_at_20']:.4f}`",
        f"- mean duplicate rate: `{data['mean_duplicate_rate']:.4f}`",
        f"- mean invalid rate: `{data['mean_invalid_rate']:.4f}`",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """执行搜索评估打分。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    cases = [case_from_mapping(row) for row in read_jsonl(args.cases)]
    results = [run_result_from_mapping(row) for row in read_jsonl(args.predictions)]
    case_by_id = {case.case_id: case for case in cases}

    scores = []
    for result in results:
        case = case_by_id.get(result.case_id)
        if case is None:
            raise ValueError(f"predictions 中存在未知 case_id: {result.case_id}")
        scores.append(score_case(case, result))

    system_names = sorted({result.system for result in results})
    if len(system_names) != 1:
        raise ValueError(f"单次 score_search 只接受一个 system，当前为: {system_names}")

    aggregate = aggregate_scores(scores, system=system_names[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "case_scores.jsonl", scores)
    write_json(args.output_dir / "aggregate.json", asdict(aggregate))
    write_markdown_report(args.output_dir / "search_metrics.md", aggregate)


if __name__ == "__main__":
    main()
