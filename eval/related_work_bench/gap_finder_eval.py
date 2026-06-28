"""Reference Gap Finder Benchmark - 查漏补缺模式评测。

评测 LLM 基于论文 title + abstract（遮住 reference list），通过搜索工具
发现该领域相关文献，并以 Mini-Survey 形式组织输出的能力。

与 agent_eval.py 的区别：
  - 任务不同：不是「写 Related Work」而是「查漏补缺 + Mini-Survey 输出」
  - 输出格式不同：要求子方向分类 + 脉络概述 + 优先级标注
  - 新增评测维度：Format Compliance（格式合规）+ Categorization Quality（分类质量）

评测指标：
  - Citation Recall / Precision / F1（与 agent_eval 相同）
  - Format Compliance Score（规则检查，不需要 LLM）
  - Categorization Quality（LLM-judge）

运行方式:
    python gap_finder_eval.py --input data/benchmark_all_v2.jsonl --sample 30
    python gap_finder_eval.py --input data/benchmark_all_v2.jsonl --sample 30 --no-skill

依赖:
    openai, rapidfuzz, tqdm, requests
"""

import argparse
import functools
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from openai import OpenAI
from tqdm import tqdm

import config
from data_pipeline import PaperRecord, load_benchmark
from run_eval import (
    EvalResult,
    AggregateMetrics,
    extract_generated_citations,
    match_citations,
    compute_aggregate,
    compute_bucket_metrics,
    normalize_for_matching,
)
from search_tools import TOOL_SCHEMAS, dispatch_tool
from agent_eval import AgentTrace
from gap_finder_prompt import (
    build_gap_finder_system_prompt,
    build_gap_finder_user_prompt,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Gold title 清洗 + Related Work 去引用标记
# =============================================================================

_VENUE_CUT = re.compile(
    r"\.\s+(?:In\s+(?:Proceedings|the\s+|\d{4})|"
    r"Advances\s+in\s+Neural|"
    r"Transactions\s+on|"
    r"International\s+(?:Conference|Journal)|"
    r"IEEE|ACM|arXiv|Journal\s+of|Proceedings\s+of|"
    r"NeurIPS|ICML|ICLR|ACL|EMNLP|CVPR|ICCV|ECCV|AAAI|IJCAI|NAACL|SIGIR|KDD|WWW|UIST)",
    re.IGNORECASE,
)


def clean_gold_title(title: str) -> str:
    """清洗 gold citation 标题：收敛到「第一条引用的纯标题」。

    PDF 解析常把多条引用粘连成一条，并混入 venue/页码/行号/页眉。
    步骤：删页眉污染 → 删连续页码/行号块 → 在第一个 venue 关键词处截断 → 去首尾标点。
    """
    t = title.strip()
    t = re.split(r"\b(?:Published as|Under review|Anonymous|Anonymized)\b",
                 t, maxsplit=1, flags=re.IGNORECASE)[0]
    t = re.sub(r"\b\d{2,4}(?:\s+\d{2,4}){2,}.*$", "", t)          # "12 648 649 650 ..."
    t = re.sub(r",?\s*pp?\.\s*\d+.*$", "", t, flags=re.IGNORECASE)
    m = _VENUE_CUT.search(t)
    if m and m.start() > 12:
        t = t[: m.start()]
    t = re.sub(r"\.\s*arXiv preprint.*$", "", t, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", t).strip().rstrip(".,;")


def match_citations_honest(gold_titles, generated_titles, hard_thr: int = 82):
    """诚实匹配：去掉「2 词重叠」噪声软匹配，只认准确 fuzzy + 强子串。

    返回 (matched_count: float, pairs: list[dict])。
    """
    if not gold_titles or not generated_titles:
        return 0.0, []
    gold_n = [normalize_for_matching(t) for t in gold_titles]
    gen_n = [normalize_for_matching(t) for t in generated_titles]

    scores: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold_n):
        for gj, gen in enumerate(gen_n):
            if len(g) < 6 or len(gen) < 6:
                continue
            from rapidfuzz import fuzz
            tsr = fuzz.token_sort_ratio(g, gen)
            pr = fuzz.partial_ratio(g, gen)
            contain = False
            if (g in gen or gen in g) and min(len(g), len(gen)) >= 18:
                gw, genw = set(g.split()), set(gen.split())
                if len(gw & genw) / max(1, min(len(gw), len(genw))) >= 0.7:
                    contain = True
            if tsr >= hard_thr:
                scores.append((tsr, gi, gj))
            elif contain:
                scores.append((max(pr, hard_thr), gi, gj))
    scores.sort(key=lambda x: -x[0])
    used_g, used_j, matched, pairs = set(), set(), 0.0, []
    for s, gi, gj in scores:
        if gi in used_g or gj in used_j:
            continue
        used_g.add(gi); used_j.add(gj); matched += 1.0
        pairs.append({"gold": gold_titles[gi], "generated": generated_titles[gj], "score": round(s, 1)})
    return matched, pairs


def recall_at_k(gold_titles, generated_titles, k: int, hard_thr: int = 82) -> float:
    """recall@k：生成列表前 k 篇命中的 gold 占比（诚实匹配）。"""
    if not gold_titles:
        return 0.0
    m, _ = match_citations_honest(gold_titles, generated_titles[:k], hard_thr)
    return m / len(gold_titles)


def strip_citations_from_text(text: str) -> str:
    """从 related work 原文中去掉引用标记，保留叙事内容。

    去掉 (Author et al., 2024)、[1,2,3]、(2024) 等模式。
    """
    text = re.sub(r"\([A-Z][a-z]+(?:\s+(?:et\s+al\.?|and|&)\s*[A-Z]?[a-z]*)*,?\s*\d{4}[a-z]?\)", "", text)
    text = re.sub(r"\[[\d,;\s]+\]", "", text)
    text = re.sub(r"\(\d{4}[a-z]?\)", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


# =============================================================================
# Format Compliance 检查（规则检查，不需要 LLM）
# =============================================================================

@dataclass
class FormatComplianceResult:
    """Mini-Survey 格式合规检查结果。"""
    score: float  # 0.0 - 1.0
    has_subsections: bool  # 有 ≥2 个子方向标题
    num_subsections: int
    has_narratives: bool  # 每个子方向有脉络概述
    has_priority_markers: bool  # 有优先级标注 (🔴🟡⚪)
    has_summary_table: bool  # 有汇总表
    has_references: bool  # 有 References 段
    violations: list[str] = field(default_factory=list)


def check_format_compliance(text: str) -> FormatComplianceResult:
    """检查生成文本是否符合 Mini-Survey 输出格式。

    评分规则（满分 1.0）：
    - 有 ≥2 个子方向标题 (### 开头): 0.25
    - 每个子方向标题后有非列表的脉络段落: 0.25
    - 有优先级标注 (🔴/🟡/⚪ 或 必须引用/建议引用/可选了解): 0.25
    - 有 References 段: 0.15
    - 有汇总表: 0.10
    """
    violations: list[str] = []
    score = 0.0

    subsection_pattern = re.compile(r"^###\s+.+", re.MULTILINE)
    subsections = subsection_pattern.findall(text)
    ref_headings = [s for s in subsections if re.search(r"reference|参考", s, re.IGNORECASE)]
    summary_headings = [s for s in subsections if re.search(r"汇总|优先级|summary|priority", s, re.IGNORECASE)]
    content_subsections = [
        s for s in subsections
        if not re.search(r"reference|参考|汇总|优先级|summary|priority", s, re.IGNORECASE)
    ]
    num_subsections = len(content_subsections)

    has_subsections = num_subsections >= 2
    if has_subsections:
        score += 0.25
    else:
        violations.append(f"子方向标题不足 2 个（找到 {num_subsections} 个）")

    has_narratives = False
    if content_subsections:
        narrative_count = 0
        for sub in content_subsections:
            escaped = re.escape(sub)
            after_match = re.search(
                escaped + r"\n\n?(.*?)(?=\n###|\n##|\Z)",
                text,
                re.DOTALL,
            )
            if after_match:
                block = after_match.group(1).strip()
                lines = [l.strip() for l in block.split("\n") if l.strip()]
                non_list_lines = [
                    l for l in lines
                    if not l.startswith("-") and not l.startswith("*") and not l.startswith(">")
                    and not l.startswith("|") and not re.match(r"^\d+\.", l)
                ]
                prose_text = " ".join(non_list_lines)
                if len(prose_text) > 40:
                    narrative_count += 1
        has_narratives = narrative_count >= min(2, num_subsections)
    if has_narratives:
        score += 0.25
    else:
        violations.append("子方向缺少脉络概述段落")

    priority_markers = re.findall(r"[🔴🟡⚪]|必须引用|建议引用|可选了解", text)
    has_priority_markers = len(priority_markers) >= 3
    if has_priority_markers:
        score += 0.25
    else:
        violations.append(f"优先级标注不足（找到 {len(priority_markers)} 个标记）")

    has_references = bool(re.search(r"##\s*References?", text, re.IGNORECASE))
    if has_references:
        score += 0.15
    else:
        violations.append("缺少 ## References 段")

    has_summary_table = bool(
        re.search(r"汇总|Summary|Priority", text, re.IGNORECASE)
        and re.search(r"\|.*\|.*\|", text)
    ) or len(summary_headings) > 0
    if has_summary_table:
        score += 0.10
    else:
        violations.append("缺少优先级汇总表")

    return FormatComplianceResult(
        score=round(score, 2),
        has_subsections=has_subsections,
        num_subsections=num_subsections,
        has_narratives=has_narratives,
        has_priority_markers=has_priority_markers,
        has_summary_table=has_summary_table,
        has_references=has_references,
        violations=violations,
    )


# =============================================================================
# Categorization Quality（LLM-judge）
# =============================================================================

def evaluate_categorization_quality(
    title: str,
    abstract: str,
    generated_text: str,
) -> dict:
    """使用 LLM-as-a-judge 评估 Mini-Survey 的分类质量。

    评估维度：
    - coverage: 子方向是否覆盖了该论文涉及的主要技术线 (1-5)
    - narrative_accuracy: 脉络叙述是否准确反映了方向演进 (1-5)
    - priority_judgment: 优先级标注是否合理 (1-5)
    """
    system_prompt = """\
你是一个严格的学术论文 Reviewer，需要评估一份「文献查漏补缺 Mini-Survey」的质量。

这份 Mini-Survey 是为一篇目标论文自动生成的，把相关文献按子方向组织并附有脉络概述和优先级标注。
你需要从以下三个维度严格评估（1-5 分）：

1. coverage_score (子方向覆盖度):
   - 1分: 子方向划分完全不合理，遗漏了最重要的研究线
   - 3分: 覆盖了主要方向但有明显遗漏，或分类粒度不当
   - 5分: 子方向划分精准，完整覆盖了该论文涉及的所有主要技术线

2. narrative_accuracy_score (脉络叙述准确性):
   - 1分: 脉络概述存在明显事实错误，或逻辑混乱
   - 3分: 脉络大致正确但过于笼统，缺少关键拐点
   - 5分: 脉络概述准确、简洁，抓住了每个方向的关键演进节点

3. priority_judgment_score (优先级判断合理性):
   - 1分: 优先级标注随意，必须引用的论文被标为可选
   - 3分: 大部分优先级合理，但有少数判断偏差
   - 5分: 优先级标注精准，必须引用的确是奠基/竞品，建议引用确实重要

请返回严格的 JSON 格式，包含上述三个字段（整数 1-5）以及一个 reason 字段。
注意：请严格只返回 JSON 字符串，不要输出任何其他内容。"""

    user_prompt = f"""\
## 目标论文标题
{title}

## 目标论文摘要
{abstract}

## 自动生成的 Mini-Survey
{generated_text}

请给出评分（JSON 格式）。"""

    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=120.0)

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=config.LLM_MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            content = response.choices[0].message.content
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                content = json_match.group(0)
            else:
                content = content.replace("```json", "").replace("```", "").strip()

            result = json.loads(content)
            return {
                "coverage_score": float(result.get("coverage_score", 0)),
                "narrative_accuracy_score": float(result.get("narrative_accuracy_score", 0)),
                "priority_judgment_score": float(result.get("priority_judgment_score", 0)),
                "reason": result.get("reason", ""),
            }
        except Exception as e:
            logger.warning(f"Categorization judge 失败 (attempt {attempt+1}/5): {e}")
            time.sleep(2)

    logger.error("Categorization judge 彻底失败")
    return {
        "coverage_score": 0.0,
        "narrative_accuracy_score": 0.0,
        "priority_judgment_score": 0.0,
        "reason": "Failed after retries",
    }


# =============================================================================
# 扩展的评测结果数据结构
# =============================================================================

@dataclass
class GapFinderResult:
    """单篇论文的查漏补缺评测结果。"""
    paper_id: str
    venue: str
    title: str

    # Citation 指标（复用现有逻辑）
    num_gold: int
    num_generated: int
    num_matched: float
    precision: float
    recall: float
    f1: float

    # Format Compliance
    format_score: float = 0.0
    format_num_subsections: int = 0
    format_has_narratives: bool = False
    format_has_priorities: bool = False
    format_violations: list[str] = field(default_factory=list)

    # Categorization Quality (LLM-judge)
    score_coverage: float = 0.0
    score_narrative_accuracy: float = 0.0
    score_priority_judgment: float = 0.0
    judge_reason: str = ""

    # Agent trace
    agent_turns: int = 0
    agent_tool_calls: int = 0
    tool_breakdown: dict = field(default_factory=dict)

    # Relaxed gold（被引 ∪ 共引邻居）指标
    num_relaxed_gold: int = 0
    relaxed_precision: float = 0.0
    relaxed_recall: float = 0.0
    relaxed_f1: float = 0.0
    relaxed_matched: float = 0.0
    recall_at_10: float = 0.0
    recall_at_20: float = 0.0

    # Raw data
    gold_titles: list[str] = field(default_factory=list)
    generated_titles: list[str] = field(default_factory=list)
    matched_pairs: list[dict] = field(default_factory=list)
    generated_text: str = ""
    error: str = ""


# 放宽 gold（被引 ∪ 共引邻居）: paper_id -> list[title]，由 CLI 预加载
RELAXED_GOLD: dict[str, list[str]] = {}


# =============================================================================
# Agent 工具调用循环（复用 agent_eval 的逻辑）
# =============================================================================

# 关键词搜索预算：超过后从工具表里移除 search_papers，强制模型转向引文图扩展。
MAX_KEYWORD_SEARCHES = int(getattr(config, "MAX_KEYWORD_SEARCHES", 6))
FINAL_MAX_TOKENS = max(config.LLM_MAX_TOKENS, 8192)

_FINAL_WRITE_PROMPT = (
    "停止搜索。现在基于你已检索到的所有论文，直接输出最终查漏补缺 Mini-Survey："
    "按 2-4 个子方向分类，每个子方向 2-3 句脉络概述 + 论文列表（每篇 🔴/🟡/⚪ + 一句话贡献），"
    "最后**必须**附 `## References` 段，每篇格式：`[P1] Title: \"完整英文标题\" | Authors: ... | Venue: ... | Year: ...`。"
    "不要再调用任何工具，不要输出思考过程，不要重复句子。"
)


def _looks_like_final(text: str) -> bool:
    """判断模型返回的 content 是否是有效的最终 Mini-Survey（而非思考/重复/截断）。"""
    if not text or len(text) < 150:
        return False
    # 退化重复检测：同一 20 字片段出现 >4 次 → 判为退化
    for i in range(0, min(len(text), 400), 20):
        frag = text[i:i + 20].strip()
        if len(frag) >= 12 and text.count(frag) > 4:
            return False
    has_refs = bool(re.search(r"##\s*References?", text, re.IGNORECASE)) or "[P1]" in text
    has_struct = bool(re.search(r"^###\s+", text, re.MULTILINE)) and bool(re.search(r"[🔴🟡⚪]", text))
    return has_refs or has_struct


def _final_write(client, messages, trace) -> str:
    """专门的"停止搜索、产出最终答案"轮，工具禁用 + 大 token 预算。"""
    msgs = messages + [{"role": "user", "content": _FINAL_WRITE_PROMPT}]
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL_NAME, messages=msgs,
                max_tokens=FINAL_MAX_TOKENS, temperature=0.2,
            )
            txt = resp.choices[0].message.content or ""
            if txt and len(txt) > 80:
                return txt
        except Exception as e:
            logger.error(f"Final write 失败 (attempt {attempt+1}): {e}")
            time.sleep(2)
    return ""


def gap_finder_generate(
    title: str,
    abstract: str,
    system_prompt: str,
    max_turns: int = config.AGENT_MAX_TURNS,
    related_work_context: str = "",
) -> tuple[str, AgentTrace]:
    """通过 function calling 循环让 LLM 搜索文献并输出 Mini-Survey。

    新增：关键词搜索预算（超额后强制引文扩展）+ 退化/截断检测 + 专门的最终产出轮。
    """
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=120.0)

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_gap_finder_user_prompt(
            title, abstract, related_work_context=related_work_context,
        )},
    ]

    trace = AgentTrace()
    search_count = 0
    nudged_expand = False

    for turn in range(max_turns):
        trace.turns = turn + 1
        is_final_turns = turn >= max_turns - 2

        # 关键词搜索超预算 → 移除 search_papers，强制引文扩展
        if search_count >= MAX_KEYWORD_SEARCHES:
            active_tools = [t for t in TOOL_SCHEMAS if t["function"]["name"] != "search_papers"]
        else:
            active_tools = TOOL_SCHEMAS

        try:
            call_kwargs: dict = {
                "model": config.LLM_MODEL_NAME,
                "messages": messages,
                "max_tokens": config.LLM_MAX_TOKENS,
                "temperature": config.LLM_TEMPERATURE,
                "tools": active_tools,
                "tool_choice": "none" if is_final_turns else "auto",
            }
            response = client.chat.completions.create(**call_kwargs)
        except Exception as e:
            logger.error(f"LLM API 调用失败 (turn {turn+1}): {e}")
            break

        msg = response.choices[0].message

        if msg.tool_calls and not is_final_turns:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                tool_args = tc.function.arguments
                if tool_name == "search_papers":
                    search_count += 1
                result = dispatch_tool(tool_name, tool_args)
                if len(result) > 8000:
                    result = result[:8000] + '..."truncated"}'
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                trace.tool_calls.append({
                    "turn": turn + 1, "tool": tool_name,
                    "args_preview": tool_args[:200], "result_length": len(result),
                })

            # 刚触发搜索预算上限时，提示一次转向扩展
            if search_count >= MAX_KEYWORD_SEARCHES and not nudged_expand:
                nudged_expand = True
                messages.append({
                    "role": "user",
                    "content": (
                        "关键词搜索已达上限，后续只能用 get_paper_references / get_paper_citations。"
                        "请对你已找到的最相关 anchor 论文做引文图扩展（拉它们的参考文献和引用它们的工作），"
                        "再据此整理最终输出。"
                    ),
                })
        else:
            # 模型未调工具：可能是想给最终答案
            if _looks_like_final(msg.content or ""):
                return msg.content, trace
            # 否则（思考/重复/截断）→ 走专门的最终产出轮
            final_text = _final_write(client, messages, trace)
            if _looks_like_final(final_text) or len(final_text) > 200:
                return final_text, trace
            if is_final_turns:
                break

    # 用完 turns / 异常退出 → 专门的最终产出轮兜底
    logger.warning("Agent 进入 final write 兜底")
    final_text = _final_write(client, messages, trace)
    if final_text and len(final_text) > 80:
        return final_text, trace

    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            content = m.get("content", "")
            if _looks_like_final(content):
                return content, trace

    return "", trace


# =============================================================================
# 单篇评测
# =============================================================================

def evaluate_single_paper(
    paper: PaperRecord,
    system_prompt: str,
    input_mode: str = "basic",
    min_gold_title_len: int = 0,
) -> GapFinderResult:
    """用查漏补缺模式评测单篇论文。

    参数:
        paper: 论文记录
        system_prompt: 系统提示
        input_mode: "basic"=只给 title+abstract; "medium"=加去引用的 related work
        min_gold_title_len: 过滤 gold title 最小长度（0=不过滤）
    """
    try:
        related_work_context = ""
        if input_mode == "medium" and paper.related_work_text:
            related_work_context = strip_citations_from_text(paper.related_work_text)
            if len(related_work_context) > 4000:
                related_work_context = related_work_context[:4000] + "...[truncated]"

        generated_text, trace = gap_finder_generate(
            title=paper.title,
            abstract=paper.abstract,
            system_prompt=system_prompt,
            related_work_context=related_work_context,
        )

        # 1) Citation 匹配（使用清洗后的 gold titles）
        raw_gold = paper.gold_citation_titles
        cleaned_gold = [clean_gold_title(t) for t in raw_gold]
        if min_gold_title_len > 0:
            cleaned_gold = [t for t in cleaned_gold if len(t) >= min_gold_title_len]

        generated_titles = extract_generated_citations(generated_text)
        # 诚实匹配（去掉噪声软匹配）
        num_matched, matched_pairs = match_citations_honest(
            cleaned_gold, generated_titles,
        )
        num_gold = len(cleaned_gold)
        num_gen = len(generated_titles)
        precision = num_matched / num_gen if num_gen > 0 else 0.0
        recall = num_matched / num_gold if num_gold > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # 1b) 放宽 gold（被引 ∪ 共引邻居）指标 + recall@k
        relaxed_gold = RELAXED_GOLD.get(paper.paper_id, [])
        relaxed_gold = [clean_gold_title(t) for t in relaxed_gold]
        relaxed_gold = [t for t in relaxed_gold if len(t) >= 8]
        if relaxed_gold:
            r_matched, _ = match_citations_honest(relaxed_gold, generated_titles)
            r_p = r_matched / num_gen if num_gen > 0 else 0.0
            r_r = r_matched / len(relaxed_gold)
            r_f1 = 2 * r_p * r_r / (r_p + r_r) if (r_p + r_r) > 0 else 0.0
            rec10 = recall_at_k(relaxed_gold, generated_titles, 10)
            rec20 = recall_at_k(relaxed_gold, generated_titles, 20)
        else:
            r_matched = r_p = r_r = r_f1 = 0.0
            rec10 = recall_at_k(cleaned_gold, generated_titles, 10)
            rec20 = recall_at_k(cleaned_gold, generated_titles, 20)

        tool_breakdown: dict = {}
        for tc in trace.tool_calls:
            tool_breakdown[tc["tool"]] = tool_breakdown.get(tc["tool"], 0) + 1

        # 2) Format Compliance
        fmt = check_format_compliance(generated_text)

        # 3) Categorization Quality (LLM-judge)
        cat_scores = evaluate_categorization_quality(
            paper.title, paper.abstract, generated_text,
        )

        trace_summary = (
            f"\n\n<!-- Gap Finder Trace: {trace.turns} turns, "
            f"{len(trace.tool_calls)} tool calls -->"
        )

        return GapFinderResult(
            paper_id=paper.paper_id,
            venue=paper.venue,
            title=paper.title,
            num_gold=num_gold,
            num_generated=num_gen,
            num_matched=round(num_matched, 1),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            format_score=fmt.score,
            format_num_subsections=fmt.num_subsections,
            format_has_narratives=fmt.has_narratives,
            format_has_priorities=fmt.has_priority_markers,
            format_violations=fmt.violations,
            score_coverage=cat_scores["coverage_score"],
            score_narrative_accuracy=cat_scores["narrative_accuracy_score"],
            score_priority_judgment=cat_scores["priority_judgment_score"],
            judge_reason=cat_scores["reason"],
            agent_turns=trace.turns,
            agent_tool_calls=len(trace.tool_calls),
            tool_breakdown=tool_breakdown,
            num_relaxed_gold=len(relaxed_gold),
            relaxed_precision=round(r_p, 4),
            relaxed_recall=round(r_r, 4),
            relaxed_f1=round(r_f1, 4),
            relaxed_matched=round(r_matched, 1),
            recall_at_10=round(rec10, 4),
            recall_at_20=round(rec20, 4),
            gold_titles=cleaned_gold,
            generated_titles=generated_titles,
            matched_pairs=matched_pairs,
            generated_text=generated_text + trace_summary,
        )
    except Exception as e:
        logger.error(f"Gap finder 评测 {paper.paper_id} 失败: {e}")
        return GapFinderResult(
            paper_id=paper.paper_id,
            venue=paper.venue,
            title=paper.title,
            num_gold=len(paper.gold_citation_titles),
            num_generated=0,
            num_matched=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            error=str(e),
        )


# =============================================================================
# 批量评测
# =============================================================================

def run_gap_finder_evaluation(
    papers: list[PaperRecord],
    workers: int = 1,
    with_skill: bool = True,
    resume_dir: Optional[Path] = None,
    input_mode: str = "basic",
    min_gold_title_len: int = 0,
) -> list[GapFinderResult]:
    """批量查漏补缺评测。

    参数:
        input_mode: "basic"=title+abstract; "medium"=加去引用的 related work 文本
        min_gold_title_len: gold title 最小字符长度，过滤噪声引用
    """
    system_prompt = build_gap_finder_system_prompt(with_skill=with_skill)

    completed_ids: set[str] = set()
    existing_results: list[GapFinderResult] = []
    if resume_dir:
        results_file = resume_dir / "results.jsonl"
        if results_file.exists():
            with open(results_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if not data.get("error"):
                                completed_ids.add(data["paper_id"])
                                existing_results.append(GapFinderResult(**{
                                    k: v for k, v in data.items()
                                    if k in GapFinderResult.__dataclass_fields__
                                }))
                        except (json.JSONDecodeError, TypeError):
                            continue
            logger.info(f"断点续传：已完成 {len(completed_ids)} 篇，跳过")

    todo_papers = [p for p in papers if p.paper_id not in completed_ids]
    results: list[GapFinderResult] = list(existing_results)

    if not todo_papers:
        logger.info("所有论文已评测完毕")
        return results

    eval_fn = functools.partial(
        evaluate_single_paper,
        system_prompt=system_prompt,
        input_mode=input_mode,
        min_gold_title_len=min_gold_title_len,
    )

    if workers <= 1:
        for paper in tqdm(todo_papers, desc="Gap Finder 评测"):
            r = eval_fn(paper)
            results.append(r)
            if resume_dir:
                _append_result(resume_dir, r)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(eval_fn, paper): paper
                for paper in todo_papers
            }
            for future in tqdm(as_completed(futures), total=len(todo_papers), desc="Gap Finder 评测"):
                r = future.result()
                results.append(r)
                if resume_dir:
                    _append_result(resume_dir, r)

    return results


def _append_result(output_dir: Path, result: GapFinderResult) -> None:
    """增量追加单条结果到 results.jsonl。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    d = asdict(result)
    d.pop("generated_text", None)
    with open(results_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


# =============================================================================
# 聚合指标（扩展 Citation P/R/F1 + Format + Categorization）
# =============================================================================

@dataclass
class GapFinderAggregateMetrics:
    """查漏补缺评测聚合指标。"""
    num_papers: int = 0
    error_count: int = 0

    # Citation 指标（严格单篇 gold + 诚实匹配）
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    avg_gold_citations: float = 0.0
    avg_generated_citations: float = 0.0
    avg_matched: float = 0.0

    # 放宽 gold（被引 ∪ 共引邻居）指标
    relaxed_precision: float = 0.0
    relaxed_recall: float = 0.0
    relaxed_f1: float = 0.0
    avg_relaxed_gold: float = 0.0
    recall_at_10: float = 0.0
    recall_at_20: float = 0.0

    # Format Compliance
    avg_format_score: float = 0.0
    format_compliance_rate: float = 0.0  # format_score >= 0.75 的比例

    # Categorization Quality
    avg_coverage: float = 0.0
    avg_narrative_accuracy: float = 0.0
    avg_priority_judgment: float = 0.0

    # Agent 统计
    avg_turns: float = 0.0
    avg_tool_calls: float = 0.0


def compute_gap_finder_aggregate(results: list[GapFinderResult]) -> GapFinderAggregateMetrics:
    """计算查漏补缺评测的聚合指标。"""
    valid = [r for r in results if not r.error]
    if not valid:
        return GapFinderAggregateMetrics(error_count=sum(1 for r in results if r.error))

    n = len(valid)
    return GapFinderAggregateMetrics(
        num_papers=n,
        error_count=sum(1 for r in results if r.error),
        macro_precision=round(sum(r.precision for r in valid) / n, 4),
        macro_recall=round(sum(r.recall for r in valid) / n, 4),
        macro_f1=round(sum(r.f1 for r in valid) / n, 4),
        avg_gold_citations=round(sum(r.num_gold for r in valid) / n, 1),
        avg_generated_citations=round(sum(r.num_generated for r in valid) / n, 1),
        avg_matched=round(sum(r.num_matched for r in valid) / n, 1),
        relaxed_precision=round(sum(r.relaxed_precision for r in valid) / n, 4),
        relaxed_recall=round(sum(r.relaxed_recall for r in valid) / n, 4),
        relaxed_f1=round(sum(r.relaxed_f1 for r in valid) / n, 4),
        avg_relaxed_gold=round(sum(r.num_relaxed_gold for r in valid) / n, 1),
        recall_at_10=round(sum(r.recall_at_10 for r in valid) / n, 4),
        recall_at_20=round(sum(r.recall_at_20 for r in valid) / n, 4),
        avg_format_score=round(sum(r.format_score for r in valid) / n, 2),
        format_compliance_rate=round(sum(1 for r in valid if r.format_score >= 0.75) / n, 4),
        avg_coverage=round(sum(r.score_coverage for r in valid) / n, 2),
        avg_narrative_accuracy=round(sum(r.score_narrative_accuracy for r in valid) / n, 2),
        avg_priority_judgment=round(sum(r.score_priority_judgment for r in valid) / n, 2),
        avg_turns=round(sum(r.agent_turns for r in valid) / n, 1),
        avg_tool_calls=round(sum(r.agent_tool_calls for r in valid) / n, 1),
    )


# =============================================================================
# 报告生成
# =============================================================================

def generate_gap_finder_report(
    results: list[GapFinderResult],
    output_dir: Path,
    model_name: str,
    with_skill: bool,
) -> None:
    """生成查漏补缺评测报告。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    overall = compute_gap_finder_aggregate(results)

    lines = [
        "# Reference Gap Finder Benchmark Report",
        "",
        f"- **模型**: {model_name}",
        f"- **模式**: Gap Finder ({'with skill' if with_skill else 'no skill'})",
        f"- **时间**: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- **论文总数**: {len(results)}",
        f"- **有效评测**: {overall.num_papers}",
        f"- **评测失败**: {overall.error_count}",
        "",
        "## Citation Metrics — 严格单篇 gold + 诚实匹配",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Macro Precision | {overall.macro_precision:.4f} |",
        f"| Macro Recall | {overall.macro_recall:.4f} |",
        f"| Macro F1 | {overall.macro_f1:.4f} |",
        f"| Avg Gold Citations | {overall.avg_gold_citations:.1f} |",
        f"| Avg Generated Citations | {overall.avg_generated_citations:.1f} |",
        f"| Avg Matched | {overall.avg_matched:.1f} |",
        "",
        "## Relaxed Metrics — 放宽 gold（被引 ∪ 共引邻居）+ recall@k",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Relaxed Macro Precision | {overall.relaxed_precision:.4f} |",
        f"| Relaxed Macro Recall | {overall.relaxed_recall:.4f} |",
        f"| **Relaxed Macro F1** | **{overall.relaxed_f1:.4f}** |",
        f"| Avg Relaxed Gold | {overall.avg_relaxed_gold:.1f} |",
        f"| Recall@10 | {overall.recall_at_10:.4f} |",
        f"| Recall@20 | {overall.recall_at_20:.4f} |",
        "",
        "## Format Compliance (格式合规)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Avg Format Score | {overall.avg_format_score:.2f} / 1.0 |",
        f"| Compliance Rate (≥0.75) | {overall.format_compliance_rate:.1%} |",
        "",
        "## Categorization Quality (分类质量, LLM-judge 1-5)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Avg Coverage | {overall.avg_coverage:.2f} / 5.0 |",
        f"| Avg Narrative Accuracy | {overall.avg_narrative_accuracy:.2f} / 5.0 |",
        f"| Avg Priority Judgment | {overall.avg_priority_judgment:.2f} / 5.0 |",
        "",
        "## Agent Statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Avg Turns | {overall.avg_turns:.1f} |",
        f"| Avg Tool Calls | {overall.avg_tool_calls:.1f} |",
        "",
    ]

    # Per-venue breakdown
    venues: dict[str, list[GapFinderResult]] = {}
    for r in results:
        if not r.error:
            venues.setdefault(r.venue, []).append(r)
    if len(venues) > 1:
        lines.append("## Per-Venue Metrics")
        lines.append("")
        lines.append("| Venue | Papers | Precision | Recall | F1 | Format | Coverage |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for venue, rs in venues.items():
            m = compute_gap_finder_aggregate(rs)
            lines.append(
                f"| {venue} | {m.num_papers} | {m.macro_precision:.4f} "
                f"| {m.macro_recall:.4f} | {m.macro_f1:.4f} "
                f"| {m.avg_format_score:.2f} | {m.avg_coverage:.2f} |"
            )
        lines.append("")

    # Worst cases
    valid_results = sorted(
        [r for r in results if not r.error],
        key=lambda r: r.f1,
    )
    lines.append("## Worst Cases (lowest F1)")
    lines.append("")
    for r in valid_results[:10]:
        lines.append(f"### {r.paper_id}: {r.title[:80]}")
        lines.append(f"- P={r.precision:.3f} R={r.recall:.3f} F1={r.f1:.3f}")
        lines.append(f"- Gold: {r.num_gold}, Generated: {r.num_generated}, Matched: {r.num_matched}")
        lines.append(f"- Format: {r.format_score:.2f} | Coverage: {r.score_coverage} | Narrative: {r.score_narrative_accuracy} | Priority: {r.score_priority_judgment}")
        if r.format_violations:
            lines.append(f"- Format violations: {'; '.join(r.format_violations)}")
        lines.append("")

    # Best cases
    best_results = sorted(
        [r for r in results if not r.error],
        key=lambda r: -r.f1,
    )
    lines.append("## Best Cases (highest F1)")
    lines.append("")
    for r in best_results[:5]:
        lines.append(f"### {r.paper_id}: {r.title[:80]}")
        lines.append(f"- P={r.precision:.3f} R={r.recall:.3f} F1={r.f1:.3f}")
        lines.append(f"- Format: {r.format_score:.2f} | Coverage: {r.score_coverage} | Narrative: {r.score_narrative_accuracy} | Priority: {r.score_priority_judgment}")
        lines.append(f"- Judge Reason: {r.judge_reason}")
        lines.append("")

    # Format violation stats
    all_violations: dict[str, int] = {}
    for r in results:
        for v in r.format_violations:
            all_violations[v] = all_violations.get(v, 0) + 1
    if all_violations:
        lines.append("## Format Violation Distribution")
        lines.append("")
        lines.append("| Violation | Count |")
        lines.append("|---|---:|")
        for v, count in sorted(all_violations.items(), key=lambda x: -x[1]):
            lines.append(f"| {v} | {count} |")
        lines.append("")

    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"报告已保存: {report_path}")

    # 详细结果 JSONL
    detail_path = output_dir / "results.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in results:
            d = asdict(r)
            d.pop("generated_text", None)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    logger.info(f"详细结果已保存: {detail_path}")

    # 生成文本单独存
    gen_dir = output_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        if r.generated_text:
            (gen_dir / f"{r.paper_id}.md").write_text(r.generated_text, encoding="utf-8")

    # 汇总 JSON
    summary = asdict(overall)
    summary["model"] = model_name
    summary["with_skill"] = with_skill
    summary["timestamp"] = datetime.now().isoformat()
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Reference Gap Finder Benchmark - 查漏补缺模式评测"
    )
    parser.add_argument("--input", type=str, required=True, help="benchmark JSONL 路径")
    parser.add_argument("--sample", type=int, default=0, help="随机采样 N 篇（0=全量）")
    parser.add_argument("--max-papers", type=int, default=0, help="最多评测 N 篇（0=全量，前 N 篇）")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="并发线程数（建议 1-2，避免 S2 API 限流）",
    )
    parser.add_argument("--output", type=str, default=None, help="结果输出目录")
    parser.add_argument("--model", type=str, default=config.LLM_MODEL_NAME)
    parser.add_argument(
        "--no-skill", action="store_true",
        help="禁用 reference-gap-finder.md skill 注入（用于 ablation）",
    )
    parser.add_argument(
        "--max-turns", type=int, default=config.AGENT_MAX_TURNS,
        help="Agent 最大工具调用循环次数",
    )
    parser.add_argument("--resume", action="store_true", help="断点续传")
    parser.add_argument(
        "--venue", type=str, default=None,
        help="只评测指定 venue（如 'ICLR 2026'）",
    )
    parser.add_argument(
        "--min-gold", type=int, default=0,
        help="最少 gold citation 数（过滤太简单的 case）",
    )
    parser.add_argument(
        "--max-gold", type=int, default=0,
        help="最多 gold citation 数（过滤太难的 case，0=不限）",
    )
    parser.add_argument(
        "--input-mode", type=str, default="basic", choices=["basic", "medium"],
        help="输入模式: basic=title+abstract; medium=加去引用的 related work 文本",
    )
    parser.add_argument(
        "--min-gold-title-len", type=int, default=0,
        help="gold title 最小字符长度，过滤噪声引用（建议 15-20）",
    )
    parser.add_argument(
        "--relaxed-gold", type=str, default=None,
        help="放宽 gold 的 JSON 文件（paper_id -> [titles]），由 build_relaxed_gold.py 生成",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印配置不实际跑")
    args = parser.parse_args()

    import random

    config.LLM_MODEL_NAME = args.model
    config.AGENT_MAX_TURNS = args.max_turns
    with_skill = not args.no_skill

    if args.relaxed_gold:
        global RELAXED_GOLD
        RELAXED_GOLD = json.loads(Path(args.relaxed_gold).read_text(encoding="utf-8"))
        logger.info(f"  已加载放宽 gold: {len(RELAXED_GOLD)} 篇")

    papers = load_benchmark(Path(args.input))

    if args.venue:
        papers = [p for p in papers if p.venue == args.venue]
    if args.min_gold > 0:
        papers = [p for p in papers if len(p.gold_citation_titles) >= args.min_gold]
    if args.max_gold > 0:
        papers = [p for p in papers if len(p.gold_citation_titles) <= args.max_gold]
    if args.sample > 0 and args.sample < len(papers):
        papers = random.sample(papers, args.sample)
    elif args.max_papers > 0:
        papers = papers[:args.max_papers]

    mode_tag = args.input_mode
    output_dir = Path(args.output) if args.output else (
        config.RESULTS_DIR / (
            f"{args.model}_gapfinder_{mode_tag}_{'withskill' if with_skill else 'noskill'}_"
            f"{datetime.now():%Y%m%d_%H%M%S}"
        )
    )

    logger.info(f"Gap Finder 评测配置:")
    logger.info(f"  模型: {args.model}")
    logger.info(f"  Skill: {'enabled' if with_skill else 'disabled'}")
    logger.info(f"  输入模式: {args.input_mode}")
    logger.info(f"  论文数: {len(papers)}")
    logger.info(f"  Max turns: {args.max_turns}")
    logger.info(f"  Workers: {args.workers}")
    logger.info(f"  min-gold-title-len: {args.min_gold_title_len}")
    logger.info(f"  输出: {output_dir}")

    if args.dry_run:
        logger.info("Dry run 模式，不实际跑评测")
        for p in papers[:5]:
            logger.info(f"  - [{p.venue}] {p.title[:60]}... (gold: {len(p.gold_citation_titles)})")
        if len(papers) > 5:
            logger.info(f"  ... 还有 {len(papers) - 5} 篇")
        return

    resume_dir = output_dir if args.resume else None

    t0 = time.time()
    results = run_gap_finder_evaluation(
        papers,
        workers=args.workers,
        with_skill=with_skill,
        resume_dir=resume_dir,
        input_mode=args.input_mode,
        min_gold_title_len=args.min_gold_title_len,
    )
    elapsed = time.time() - t0

    generate_gap_finder_report(results, output_dir, args.model, with_skill=with_skill)

    overall = compute_gap_finder_aggregate(results)
    print(f"\n{'='*70}")
    print(f"Gap Finder 评测完成 | 模型: {args.model} | 输入: {args.input_mode} | 耗时: {elapsed:.0f}s")
    print(f"论文数: {overall.num_papers} | 失败: {overall.error_count}")
    print(f"--- Citation Metrics (严格单篇 gold + 诚实匹配) ---")
    print(f"  Macro Precision: {overall.macro_precision:.4f}")
    print(f"  Macro Recall:    {overall.macro_recall:.4f}")
    print(f"  Macro F1:        {overall.macro_f1:.4f}")
    print(f"--- Relaxed Metrics (放宽 gold + recall@k) ---")
    print(f"  Relaxed P/R/F1:  {overall.relaxed_precision:.4f} / {overall.relaxed_recall:.4f} / {overall.relaxed_f1:.4f}")
    print(f"  Recall@10/@20:   {overall.recall_at_10:.4f} / {overall.recall_at_20:.4f}")
    print(f"  Avg Relaxed Gold:{overall.avg_relaxed_gold:.1f}")
    print(f"--- Format Compliance ---")
    print(f"  Avg Format Score:    {overall.avg_format_score:.2f} / 1.0")
    print(f"  Compliance Rate:     {overall.format_compliance_rate:.1%}")
    print(f"--- Categorization Quality ---")
    print(f"  Avg Coverage:            {overall.avg_coverage:.2f} / 5.0")
    print(f"  Avg Narrative Accuracy:  {overall.avg_narrative_accuracy:.2f} / 5.0")
    print(f"  Avg Priority Judgment:   {overall.avg_priority_judgment:.2f} / 5.0")
    print(f"报告: {output_dir / 'report.md'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
