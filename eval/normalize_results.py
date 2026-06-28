"""把 runner 原始输出整理成可打分的 predictions JSONL。

runner 有时会返回纯 JSON，有时会把 JSON 包在 Markdown 代码块或解释文字中。
本脚本会尽量抽取第一个 JSON object，并统一输出 RunResult schema。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from search_eval.jsonl import read_jsonl, write_jsonl

JSON_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含 input、output、system。
    """

    parser = argparse.ArgumentParser(description="规范化 runner 原始输出")
    parser.add_argument("--input", required=True, type=Path, help="raw outputs JSONL")
    parser.add_argument("--output", required=True, type=Path, help="normalized predictions JSONL")
    parser.add_argument("--system", required=True, help="系统名，例如 baseline_cursor")
    return parser.parse_args()


def extract_json_object(text: str) -> dict[str, Any]:
    """从文本中抽取 JSON object。

    参数:
        text: 原始模型输出。
    返回值:
        解析出的 JSON object。
    """

    stripped = text.strip()
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    block_match = JSON_BLOCK_PATTERN.search(stripped)
    if block_match:
        value = json.loads(block_match.group(1))
        if isinstance(value, dict):
            return value

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        value = json.loads(stripped[start : end + 1])
        if isinstance(value, dict):
            return value
    raise ValueError("无法从 raw_response 中解析 JSON object")


def normalize_row(row: dict[str, Any], system: str) -> dict[str, Any]:
    """规范化单行 runner 输出。

    参数:
        row: raw output 行。
        system: 系统名。
    返回值:
        统一 predictions JSON object。
    """

    case_id = row.get("case_id") or row.get("id")
    if not case_id:
        raise ValueError("raw output 缺少 case_id/id")

    if isinstance(row.get("predicted_papers"), list):
        predicted_papers = row["predicted_papers"]
        raw_response = row.get("raw_response")
    else:
        raw_response = str(row.get("raw_response") or row.get("response") or "")
        try:
            parsed = extract_json_object(raw_response)
            predicted_papers = parsed.get("predicted_papers") or parsed.get("papers") or parsed.get("results") or []
        except ValueError as error:
            predicted_papers = []
            metadata = row.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            metadata["normalize_error"] = str(error)
            row["metadata"] = metadata

    if not isinstance(predicted_papers, list):
        raise ValueError(f"{case_id} 的 predicted_papers 不是数组")

    return {
        "case_id": case_id,
        "system": system,
        "predicted_papers": predicted_papers,
        "raw_response": raw_response,
        "metadata": row.get("metadata", {}),
    }


def prefer_better_row(current: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """同一 case_id 出现多行时，优先保留成功解析且候选论文更多的行。

    参数:
        current: 当前已保留行。
        candidate: 新候选行。
    返回值:
        应保留的行。
    """

    current_count = len(current.get("predicted_papers", [])) if isinstance(current.get("predicted_papers"), list) else 0
    candidate_count = (
        len(candidate.get("predicted_papers", [])) if isinstance(candidate.get("predicted_papers"), list) else 0
    )
    if candidate_count > current_count:
        return candidate
    return current


def main() -> None:
    """执行结果规范化。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    rows_by_case_id: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(args.input):
        normalized = normalize_row(row, args.system)
        case_id = str(normalized["case_id"])
        if case_id in rows_by_case_id:
            rows_by_case_id[case_id] = prefer_better_row(rows_by_case_id[case_id], normalized)
        else:
            rows_by_case_id[case_id] = normalized
    write_jsonl(args.output, rows_by_case_id.values())


if __name__ == "__main__":
    main()
