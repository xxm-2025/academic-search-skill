"""合并多个 eval cases JSONL。

本脚本用于把 Sage、ScholarGym、AutoResearchBench 等分别转换出的 JSONL
合并成一个总测试集。合并时会检查 case_id 是否重复，并按输入文件顺序保留样本。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from search_eval.jsonl import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含 inputs 和 output。
    """

    parser = argparse.ArgumentParser(description="合并 eval cases JSONL")
    parser.add_argument("--output", required=True, type=Path, help="合并后的 JSONL 输出路径")
    parser.add_argument("--limit", type=int, default=None, help="最多输出多少条")
    parser.add_argument("inputs", nargs="+", type=Path, help="一个或多个 eval cases JSONL")
    return parser.parse_args()


def main() -> None:
    """执行合并。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    rows = []
    seen_ids: set[str] = set()
    for input_path in args.inputs:
        for row in read_jsonl(input_path):
            case_id = str(row.get("case_id") or row.get("id"))
            if case_id in seen_ids:
                raise ValueError(f"重复 case_id: {case_id}")
            seen_ids.add(case_id)
            rows.append(row)
    if args.limit is not None:
        rows = rows[: args.limit]
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    main()
