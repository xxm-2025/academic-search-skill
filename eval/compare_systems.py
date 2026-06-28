"""比较 baseline 与工具组的搜索评估结果。

输入两个 score_search.py 生成的 case_scores.jsonl，按 case_id 对齐后输出每条
样本的指标差值和总体差值，便于直接看工具是否提升 Recall、Precision 和 F1。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
from typing import Any

from search_eval.jsonl import read_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含 baseline、tool 和 output_dir。
    """

    parser = argparse.ArgumentParser(description="比较两组搜索评估结果")
    parser.add_argument("--baseline", required=True, type=Path, help="baseline case_scores.jsonl")
    parser.add_argument("--tool", required=True, type=Path, help="tool case_scores.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path, help="比较报告输出目录")
    return parser.parse_args()


def index_by_case(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按 case_id 建索引。

    参数:
        rows: case score 行。
    返回值:
        case_id 到行对象的映射。
    """

    return {str(row["case_id"]): row for row in rows}


def numeric_delta(tool_row: dict[str, Any], baseline_row: dict[str, Any], key: str) -> float:
    """计算单个数值字段差值。

    参数:
        tool_row: 工具组分数行。
        baseline_row: baseline 分数行。
        key: 指标字段名。
    返回值:
        tool - baseline。
    """

    return float(tool_row[key]) - float(baseline_row[key])


def main() -> None:
    """执行系统比较。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    baseline = index_by_case(read_jsonl(args.baseline))
    tool = index_by_case(read_jsonl(args.tool))
    common_case_ids = sorted(set(baseline) & set(tool))

    deltas: list[dict[str, Any]] = []
    for case_id in common_case_ids:
        baseline_row = baseline[case_id]
        tool_row = tool[case_id]
        deltas.append(
            {
                "case_id": case_id,
                "delta_recall_at_20": numeric_delta(tool_row, baseline_row, "recall_at_20"),
                "delta_recall_at_50": numeric_delta(tool_row, baseline_row, "recall_at_50"),
                "delta_precision_at_20": numeric_delta(tool_row, baseline_row, "precision_at_20"),
                "delta_f1_at_20": numeric_delta(tool_row, baseline_row, "f1_at_20"),
                "delta_invalid_rate": numeric_delta(tool_row, baseline_row, "invalid_rate"),
                "delta_duplicate_rate": numeric_delta(tool_row, baseline_row, "duplicate_rate"),
            }
        )

    summary = {
        "common_case_count": len(common_case_ids),
        "mean_delta_recall_at_20": mean(row["delta_recall_at_20"] for row in deltas) if deltas else 0.0,
        "mean_delta_recall_at_50": mean(row["delta_recall_at_50"] for row in deltas) if deltas else 0.0,
        "mean_delta_precision_at_20": mean(row["delta_precision_at_20"] for row in deltas) if deltas else 0.0,
        "mean_delta_f1_at_20": mean(row["delta_f1_at_20"] for row in deltas) if deltas else 0.0,
        "mean_delta_invalid_rate": mean(row["delta_invalid_rate"] for row in deltas) if deltas else 0.0,
        "mean_delta_duplicate_rate": mean(row["delta_duplicate_rate"] for row in deltas) if deltas else 0.0,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "case_deltas.jsonl", deltas)
    write_json(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
