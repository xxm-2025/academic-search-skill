#!/usr/bin/env python3
"""命令行包装：让外部 agent（Codex/Claude Code）复用与 harness 完全相同的 S2 搜索工具。

用法：
    python3 s2cli.py search_papers '{"query": "...", "limit": 10}'
    python3 s2cli.py get_paper_references '{"paper_id": "...", "limit": 20}'
    python3 s2cli.py get_paper_citations '{"paper_id": "...", "limit": 20}'
    python3 s2cli.py get_paper_details '{"paper_id": "..."}'
    python3 s2cli.py web_search '{"query": "..."}'

输出：工具返回的 JSON 字符串（与 harness 内部 dispatch_tool 一致）。
"""
import sys

from search_tools import dispatch_tool


def main() -> int:
    if len(sys.argv) < 2:
        print('用法: python3 s2cli.py <tool_name> \'<json_args>\'', file=sys.stderr)
        return 2
    tool_name = sys.argv[1]
    args_json = sys.argv[2] if len(sys.argv) > 2 else "{}"
    try:
        print(dispatch_tool(tool_name, args_json))
        return 0
    except Exception as e:  # noqa: BLE001
        print(f'{{"error": "{type(e).__name__}: {e}"}}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
