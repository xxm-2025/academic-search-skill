"""用外部命令批量运行搜索评估 prompt。

这是通用自动化入口：脚本逐条读取 eval cases，把 prompt 通过 stdin 传给
用户指定命令，并把 stdout 保存为 raw outputs JSONL。命令可以是任意能从
stdin 读取 prompt 的 CLI，例如自建模型脚本、Cursor CLI 包装器或其他 agent。
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from search_eval.jsonl import read_jsonl, write_jsonl
from search_eval.prompts import build_baseline_prompt, build_tool_prompt
from search_eval.serialization import case_from_mapping


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含 cases、output、system、mode、command 等参数。
    """

    parser = argparse.ArgumentParser(description="通过外部命令批量运行搜索 prompt")
    parser.add_argument("--cases", required=True, type=Path, help="统一格式 eval cases JSONL")
    parser.add_argument("--output", required=True, type=Path, help="raw outputs JSONL")
    parser.add_argument("--system", required=True, help="系统名")
    parser.add_argument("--mode", choices=["baseline", "tool"], required=True, help="prompt 模式")
    parser.add_argument("--max-papers", type=int, default=50, help="每条 query 最多返回论文数")
    parser.add_argument("--timeout-sec", type=int, default=600, help="单条样本超时时间")
    parser.add_argument("command", nargs="+", help="外部命令；prompt 会写入 stdin")
    return parser.parse_args()


def build_prompt(mode: str, case: object, max_papers: int) -> str:
    """按模式构造 prompt。

    参数:
        mode: baseline 或 tool。
        case: EvaluationCase 实例。
        max_papers: 最多返回论文数。
    返回值:
        prompt 字符串。
    """

    if mode == "baseline":
        return build_baseline_prompt(case, max_papers=max_papers)
    return build_tool_prompt(case, max_papers=max_papers)


def main() -> None:
    """执行批量 runner。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    cases = [case_from_mapping(row) for row in read_jsonl(args.cases)]
    rows = []

    for case in cases:
        prompt = build_prompt(args.mode, case, args.max_papers)
        start_time = time.monotonic()
        completed = subprocess.run(
            args.command,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=args.timeout_sec,
            check=False,
        )
        elapsed_sec = time.monotonic() - start_time
        rows.append(
            {
                "case_id": case.case_id,
                "system": args.system,
                "raw_response": completed.stdout,
                "metadata": {
                    "elapsed_sec": elapsed_sec,
                    "returncode": completed.returncode,
                    "stderr": completed.stderr,
                },
            }
        )
        write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
