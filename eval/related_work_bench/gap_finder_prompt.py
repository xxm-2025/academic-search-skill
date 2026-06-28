"""Reference Gap Finder - Prompt 构建模块。

为 gap_finder_eval.py 提供 system / user prompt 构建函数。
两组对比：
  - with_skill: 注入 reference-gap-finder.md 完整策略
  - no_skill:   只给基本指令 + 工具
"""

from pathlib import Path

import config

GAP_FINDER_SKILL_PATH = Path(config.SEARCH_SKILL_PATH).parent / "reference-gap-finder.md"
# 真实 Cursor 使用时 agent 先读 SKILL.md（入口），再读 reference-gap-finder.md。
# 评测注入两者以保持一致。
ENTRY_SKILL_PATH = Path(config.SEARCH_SKILL_PATH)


def _load_file(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


# ─────────────────────────────────────────────────────────────
# 两组共享的工具说明和基础输出要求
# ─────────────────────────────────────────────────────────────

_BASE_TOOLS = """\
## 可用工具

你可以通过 function calling 使用以下搜索工具：

1. **search_papers** — 关键词搜索论文（返回标题/摘要/年份/引用数/paper_id）。
2. **get_paper_details** — 获取某论文详情（标题、摘要、引用数等）。
3. **get_paper_citations** — 获取引用某论文的后续工作（前向引用扩展）。
4. **get_paper_references** — 获取某论文的参考文献列表（反向引用追溯）。
5. **web_search** — 网络搜索（补充学术索引未收录的论文）。"""

_BASE_OUTPUT_FORMAT = """\
## 输出格式要求

⚠️ **严禁直接列论文清单。** 你必须把找到的论文按 2-4 个子方向组织成「轻量级 Mini-Survey」。

每个子方向的格式：

### [子方向名称]（如：Adaptive Retrieval-Augmented Generation）

[2-3 句脉络概述：该方向从 XX 提出了 YY 范式开始，到 ZZ 解决了 WW 问题。]

- 🔴 **Paper Title** (Year, Venue): 一句话贡献概述
- 🟡 **Paper Title** (Year, Venue): 一句话贡献概述
- ⚪ **Paper Title** (Year, Venue): 一句话贡献概述

> 💡 与用户研究的关联：...

优先级标注含义：
- 🔴 必须引用：领域奠基 / 直接竞品 / 方法来源
- 🟡 建议引用：重要改进 / 审稿人可能会问
- ⚪ 可选了解：交叉领域 / 扩展阅读

最后附一个「📋 补充优先级汇总」表格，列出所有论文的优先级和理由。

## References 格式

在 Mini-Survey 所有子方向之后，追加一个 ## References 段，每篇论文格式：
[P1] Title: "完整英文原标题" | Authors: 作者列表 | Venue: 会议/期刊 | Year: 年份

## 关键约束

1. 只引用你通过搜索确认存在的真实论文，不要编造
2. 尽可能多地发现高度相关的文献（建议 15-25 篇），提高召回率
3. 直接输出最终的 Mini-Survey 文本，不要输出思考过程
4. 子方向数量 2-4 个，每个子方向必须有脉络概述
5. 每篇论文的「一句话贡献」必须说清楚这篇对该方向做了什么，不是重复标题"""


def build_gap_finder_system_prompt(with_skill: bool = True) -> str:
    """构建 gap finder 模式的 system prompt。"""
    if with_skill:
        entry_content = _load_file(ENTRY_SKILL_PATH)
        skill_content = _load_file(GAP_FINDER_SKILL_PATH)
        return f"""\
你是一个学术论文文献查漏补缺专家，配备了文献搜索工具。
你将收到一篇论文的标题和摘要。你的任务是：帮助作者发现该领域内重要但可能遗漏的参考文献，并以轻量级 Mini-Survey 的形式组织输出。

{_BASE_TOOLS}

{_BASE_OUTPUT_FORMAT}

## 学术检索总规范（academic-search SKILL.md，入口）

{entry_content}

## 查漏补缺搜索策略（Reference Gap Finder Workflow）

请严格参考以下策略进行搜索和输出组织：

{skill_content}
"""
    else:
        return f"""\
你是一个学术论文文献查漏补缺专家，配备了文献搜索工具。
你将收到一篇论文的标题和摘要。你的任务是：帮助作者发现该领域内重要但可能遗漏的参考文献，并以轻量级 Mini-Survey 的形式组织输出。

{_BASE_TOOLS}

请使用搜索工具查找相关文献，然后按子方向分类组织输出。

{_BASE_OUTPUT_FORMAT}
"""


def build_gap_finder_user_prompt(
    title: str,
    abstract: str,
    related_work_context: str = "",
) -> str:
    """构建 gap finder 模式的 user prompt。

    参数:
        title: 论文标题
        abstract: 论文摘要
        related_work_context: (Medium 模式) 去掉引用标记的 related work 原文，
            让 agent 知道论文讨论了哪些具体方向
    """
    context_block = ""
    if related_work_context:
        context_block = f"""
## 我的 Related Work 草稿（供参考，引用已去除）

以下是我已写好的 Related Work 部分的内容概要，请据此判断我已经覆盖了哪些方向，\
重点搜索我可能遗漏的方向和论文。

{related_work_context}
"""

    return f"""\
我正在写一篇论文，需要你帮我查漏补缺——找出这个领域内我可能遗漏的重要参考文献。

## 我的论文标题
{title}

## 我的论文摘要
{abstract}
{context_block}
请先充分搜索相关文献（建议找到 15-25 篇高度相关的文献），覆盖不同子方向，\
然后以 Mini-Survey 的形式组织输出（按子方向分类，每篇附优先级标注和一句话贡献概述）。
最后附 ## References 列表。"""
