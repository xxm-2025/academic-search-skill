"""搜索评估 runner 使用的 prompt 模板。

Baseline prompt 只要求普通学术搜索；tool prompt 明确要求使用
academic-search workflow 的收集、引用扩展、筛选思想。二者输出 schema 完全
一致，保证后续打分只比较搜索质量。
"""

from __future__ import annotations

from search_eval.schema import EvaluationCase

OUTPUT_SCHEMA = """\
只输出一个 JSON object，不要 Markdown，不要解释：
{
  "predicted_papers": [
    {
      "title": "论文标题",
      "authors": "作者；不知道可留空",
      "year": 2024,
      "url": "稳定论文链接；优先 arXiv/OpenReview/ACL/PMLR/proceedings",
      "arxiv_id": "如果有",
      "doi": "如果有",
      "reason": "一句话说明为什么相关"
    }
  ]
}
"""


def build_baseline_prompt(case: EvaluationCase, max_papers: int) -> str:
    """构造 baseline 搜索 prompt。

    参数:
        case: 评估样本。
        max_papers: 最多返回论文数。
    返回值:
        prompt 字符串。
    """

    date_constraint = f"\n搜索时点约束：只返回 {case.query_date} 之前发表的论文。" if case.query_date else ""
    return f"""\
你正在做学术论文搜索评估。请根据 query 找出最相关的论文，最多返回 {max_papers} 篇。{date_constraint}

Query:
{case.query}

要求：
- 尽量覆盖所有符合 query 的论文，而不是只给代表作。
- 不要返回不存在的论文。
- 同一篇论文只返回一次。
- 如果能确认 arXiv ID 或 DOI，必须填写。

{OUTPUT_SCHEMA}
"""


def build_tool_prompt(case: EvaluationCase, max_papers: int) -> str:
    """构造工具组搜索 prompt。

    参数:
        case: 评估样本。
        max_papers: 最多返回论文数。
    返回值:
        prompt 字符串。
    """

    date_constraint = f"\n搜索时点约束：只返回 {case.query_date} 之前发表的论文。" if case.query_date else ""
    return f"""\
你正在做学术论文搜索评估。请使用 academic-search workflow 的方法完成搜索：
1. 先围绕 query 改写多轮检索词。
2. 从 seed papers 出发做 backward / forward citation expansion。
3. 对候选论文按 query 条件筛选，优先保证 recall，再控制 precision。
4. 返回最多 {max_papers} 篇最相关论文。{date_constraint}

Query:
{case.query}

硬性要求：
- 只评估搜索质量，不需要下载 PDF，不需要写 Related Work。
- 不要返回不存在的论文。
- 同一篇论文只返回一次。
- 如果能确认 arXiv ID 或 DOI，必须填写。

{OUTPUT_SCHEMA}
"""
