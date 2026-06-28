"""从多个 eval cases 文件中均衡抽样。

本脚本用于构造 smoke test / 小规模评估集，例如从 Sage、ScholarGym、
AutoResearchBench 各取 10 条，合并成 balanced 30。它只按输入文件顺序截取，
不随机采样，保证每次运行可复现。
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
        argparse.Namespace，包含每个输入文件的抽样条数和输出路径。
    """

    parser = argparse.ArgumentParser(description="构造均衡 eval 子集")
    parser.add_argument("--per-file", required=True, type=int, help="每个输入文件取多少条")
    parser.add_argument("--output", required=True, type=Path, help="输出 JSONL 文件")
    parser.add_argument("inputs", nargs="+", type=Path, help="输入 eval cases JSONL")
    return parser.parse_args()


def main() -> None:
    """执行均衡抽样。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    rows = []
    seen_ids: set[str] = set()
    for input_path in args.inputs:
        selected = read_jsonl(input_path)[: args.per_file]
        for row in selected:
            case_id = str(row.get("case_id") or row.get("id"))
            if case_id in seen_ids:
                raise ValueError(f"重复 case_id: {case_id}")
            seen_ids.add(case_id)
            rows.append(row)
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    main()
