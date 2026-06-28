"""Related Work Benchmark - 搜索增强评测（Agent 模式）。

与 run_eval.py (baseline) 不同，本脚本让 LLM 通过 function calling
调用 S2 API + SERP 搜索工具，模拟 agent 的工具调用循环：

  LLM 收到 title+abstract → 调 search_papers → 读结果 → 调 get_paper_references
  → ... → 最终输出 Related Work + References

这样 LLM 不再纯靠参数知识，而是基于检索到的真实论文来写 Related Work。

评测指标与 run_eval.py 相同：gold citations 的 precision / recall / F1。

运行方式:
    python agent_eval.py --input data/benchmark_all.jsonl --max-papers 10 --workers 2

依赖:
    openai, rapidfuzz, tqdm, requests
"""

import argparse
import json
import logging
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
    generate_report,
    normalize_for_matching,
    evaluate_related_work_quality,
)
from search_tools import TOOL_SCHEMAS, dispatch_tool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Agent System Prompt
# =============================================================================

def _load_skill_file(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    logger.warning(f"Skill 文件不存在: {path}")
    return ""


def build_agent_system_prompt(with_skill: bool = True) -> str:
    """构建 agent 模式的 system prompt。

    参数:
        with_skill: 是否注入 academic-search SKILL（搜索策略 + 写作规范）

    返回:
        完整的 system prompt 文本
    """
    # 基础工具说明（两组都有）
    base_tools = """## 可用工具

你可以通过 function calling 使用以下搜索工具：

1. **search_papers** — 在学术索引后端搜索论文（主要工具）。建议提取摘要中的多个核心关键词进行多次搜索，以覆盖不同子方向。
2. **get_paper_details** — 获取特定论文的详细信息（标题、摘要、引用数等）
3. **get_paper_citations** — 获取引用某论文的后续工作（前向引用扩展）
4. **get_paper_references** — 获取某论文的参考文献列表（反向引用追溯）。这是寻找该领域基础工作（Baselines）的极佳方法。
5. **web_search** — 网络搜索（补充学术索引未收录的论文）"""

    # 基础输出要求（两组都有）
    base_output = """## 输出要求

1. 正文使用 [P1], [P2] 等编号引用
2. 文末给出 ## References 列表，**必须严格使用以下格式**：
   [P1] Title: "完整英文原标题" | Authors: 作者列表 | Venue: 会议/期刊 | Year: 年份
3. 标题必须是论文的完整英文原标题（从搜索结果中获取），放在 Title: 后面并用双引号包裹。
4. 只引用你通过搜索确认存在的真实论文，不要编造
5. 只写 Related Work 部分，不要写 Introduction 或 Method
6. 直接输出最终的 Related Work 文本，不要输出你的思考过程
7. 尽可能多地引用高度相关的文献（建议 15-25 篇），以全面覆盖该领域的前沿和基础工作，提高引用的召回率（Recall）。"""

    if with_skill:
        # 注入完整的 academic-search SKILL + write-related-work 规范
        search_skill = _load_skill_file(config.SEARCH_SKILL_PATH)
        write_skill = _load_skill_file(config.WRITE_RW_SKILL_PATH)

        return f"""你是一个学术论文写作专家，配备了文献搜索工具。
你将收到一篇论文的标题和摘要，任务是为它写一段高质量的 Related Work。

{base_tools}

{base_output}

## 文献调研策略（Academic Search Workflow）

请参考以下策略进行搜索。注意：忽略其中关于“输出结构”（如矩阵、主表、演化主线）以及“强制 fetch 验证”的要求，最终输出必须严格遵循上方的【输出要求】。

{search_skill}

## Related Work 写作规范

{write_skill}
"""
    else:
        # 无 SKILL：只给基本指令 + 工具，不给搜索策略
        return f"""你是一个学术论文写作专家，配备了文献搜索工具。
你将收到一篇论文的标题和摘要，任务是为它写一段高质量的 Related Work。

{base_tools}

请使用搜索工具查找相关文献，然后基于检索到的论文写 Related Work。

{base_output}
"""


def build_agent_user_prompt(title: str, abstract: str) -> str:
    """构建 agent 模式的 user prompt。

    参数:
        title: 论文标题
        abstract: 论文摘要

    返回:
        user prompt 文本
    """
    return f"""请为以下论文写 Related Work。
你应该先使用搜索工具查找相关文献，然后基于检索到的真实论文来写。为了提高引用的覆盖率，请务必进行多轮搜索，尝试不同的关键词组合，并利用前向/反向引用工具寻找更多相关文献。

## 论文标题
{title}

## 摘要
{abstract}

请先充分搜索相关文献（建议找到 15-25 篇高度相关的文献），然后输出 Related Work 正文（含 [P1] 引用）和 ## References 列表。"""


# =============================================================================
# Agent 工具调用循环
# =============================================================================

@dataclass
class AgentTrace:
    """记录 agent 的完整工具调用过程。"""
    turns: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    total_tokens_estimate: int = 0


def agent_generate(
    title: str,
    abstract: str,
    system_prompt: str,
    max_turns: int = config.AGENT_MAX_TURNS,
) -> tuple[str, AgentTrace]:
    """通过 function calling 循环让 LLM 搜索文献并写 Related Work。

    参数:
        title: 论文标题
        abstract: 论文摘要
        system_prompt: 预构建的 system prompt
        max_turns: 最大循环轮次（防止无限调用）

    返回:
        (生成的文本, agent 调用追踪记录)
    """
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=120.0)

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_agent_user_prompt(title, abstract)},
    ]

    trace = AgentTrace()

    for turn in range(max_turns):
        trace.turns = turn + 1

        # 最后 2 轮强制禁用 tool_choice，迫使模型输出最终文本
        is_final_turns = (turn >= max_turns - 2)

        try:
            call_kwargs: dict = {
                "model": config.LLM_MODEL_NAME,
                "messages": messages,
                "max_tokens": config.LLM_MAX_TOKENS,
                "temperature": config.LLM_TEMPERATURE,
            }
            if is_final_turns:
                # 不传 tools，强制模型生成文本回复
                call_kwargs["tools"] = TOOL_SCHEMAS
                call_kwargs["tool_choice"] = "none"
            else:
                call_kwargs["tools"] = TOOL_SCHEMAS
                call_kwargs["tool_choice"] = "auto"

            response = client.chat.completions.create(**call_kwargs)
        except Exception as e:
            logger.error(f"LLM API 调用失败 (turn {turn+1}): {e}")
            break

        msg = response.choices[0].message

        if msg.tool_calls and not is_final_turns:
            # 有工具调用：执行并把结果追加到 messages
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                tool_args = tc.function.arguments
                logger.debug(f"  Tool call: {tool_name}({tool_args[:100]}...)")

                result = dispatch_tool(tool_name, tool_args)

                # 截断过长结果防止 context 爆炸
                if len(result) > 8000:
                    result = result[:8000] + '..."truncated"}'

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

                trace.tool_calls.append({
                    "turn": turn + 1,
                    "tool": tool_name,
                    "args_preview": tool_args[:200],
                    "result_length": len(result),
                })

        else:
            # 无工具调用 = 最终回复
            if msg.content and len(msg.content) > 50:
                return msg.content, trace
            # 如果内容太短，继续循环（可能模型只输出了空内容）
            if is_final_turns:
                break

    # 循环结束仍未产出最终文本 → 强制发一次不带 tools 的请求
    logger.warning("Agent 用完所有 turns，发送 final summary 请求")
    messages.append({
        "role": "user",
        "content": (
            "你已经完成了文献搜索。请现在基于你搜索到的所有论文，"
            "直接输出 Related Work 正文（含 [P1] 引用）和 ## References 列表。"
            "不要再调用任何工具。"
        ),
    })
    try:
        response = client.chat.completions.create(
            model=config.LLM_MODEL_NAME,
            messages=messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
        )
        final_text = response.choices[0].message.content or ""
        if final_text and len(final_text) > 50:
            return final_text, trace
    except Exception as e:
        logger.error(f"Final summary 请求失败: {e}")

    # 最后 fallback：从历史 assistant 消息中提取
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            content = m.get("content", "")
            if content and len(content) > 50:
                return content, trace

    return "", trace


# =============================================================================
# 评测核心
# =============================================================================

def evaluate_single_paper_agent(
    paper: PaperRecord,
    system_prompt: str,
) -> EvalResult:
    """用 agent 模式评测单篇论文。

    参数:
        paper: 论文记录
        system_prompt: agent system prompt

    返回:
        评测结果（含 agent trace 信息）
    """
    try:
        generated_text, trace = agent_generate(
            title=paper.title,
            abstract=paper.abstract,
            system_prompt=system_prompt,
        )

        generated_titles = extract_generated_citations(generated_text)

        num_matched, matched_pairs = match_citations(
            paper.gold_citation_titles, generated_titles
        )

        num_gold = len(paper.gold_citation_titles)
        num_gen = len(generated_titles)

        precision = num_matched / num_gen if num_gen > 0 else 0.0
        recall = num_matched / num_gold if num_gold > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # LLM-as-a-judge 打分
        judge_scores = evaluate_related_work_quality(paper.title, paper.abstract, generated_text, paper.related_work)

        # 在 generated_text 末尾附加 trace 摘要
        trace_summary = (
            f"\n\n<!-- Agent Trace: {trace.turns} turns, "
            f"{len(trace.tool_calls)} tool calls -->"
        )

        return EvalResult(
            paper_id=paper.paper_id,
            venue=paper.venue,
            title=paper.title,
            num_gold=num_gold,
            num_generated=num_gen,
            num_matched=num_matched,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            score_coherence=judge_scores["coherence_score"],
            score_critical_analysis=judge_scores["critical_analysis_score"],
            score_relevance=judge_scores["relevance_score"],
            judge_reason=judge_scores["reason"],
            gold_titles=paper.gold_citation_titles,
            generated_titles=generated_titles,
            matched_pairs=matched_pairs,
            generated_text=generated_text + trace_summary,
        )
    except Exception as e:
        logger.error(f"Agent 评测 {paper.paper_id} 失败: {e}")
        return EvalResult(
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


def run_agent_evaluation(
    papers: list[PaperRecord],
    workers: int = 1,
    with_skill: bool = True,
) -> list[EvalResult]:
    """批量 agent 评测。

    注意：agent 模式涉及大量 API 调用（S2 + LLM），并发数不宜太高。
    建议 workers <= 2，避免 S2 429。

    参数:
        papers: 论文记录列表
        workers: 并发线程数（建议 1-2）
        with_skill: 是否注入 academic-search + write-related-work skill

    返回:
        评测结果列表
    """
    system_prompt = build_agent_system_prompt(with_skill=with_skill)
    results: list[EvalResult] = []

    if workers <= 1:
        for paper in tqdm(papers, desc="Agent 评测"):
            results.append(evaluate_single_paper_agent(paper, system_prompt))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_single_paper_agent, paper, system_prompt): paper
                for paper in papers
            }
            for future in tqdm(as_completed(futures), total=len(papers), desc="Agent 评测"):
                results.append(future.result())

    return results


# =============================================================================
# Agent 专属报告增强：在标准报告基础上追加 agent 统计
# =============================================================================

def generate_agent_report(
    results: list[EvalResult],
    output_dir: Path,
    model_name: str,
    with_skill: bool,
) -> None:
    """生成 agent 模式评测报告。

    复用 run_eval 的标准报告，额外追加 agent 调用统计。

    参数:
        results: 评测结果列表
        output_dir: 输出目录
        model_name: 模型名称
        with_skill: 是否启用 skill
    """
    generate_report(results, output_dir, f"{model_name}_agent")

    # 追加 agent 模式专属信息到报告
    report_path = output_dir / "report.md"
    extra_lines = [
        "",
        "## Agent Mode Info",
        "",
        f"- **Mode**: Search-augmented ({config.SEARCH_BACKEND} backend + optional web search)",
        f"- **Skill injection**: {'enabled' if with_skill else 'disabled'}",
        f"- **Max turns per paper**: {config.AGENT_MAX_TURNS}",
        f"- **S2 API key**: {'configured' if config.S2_API_KEY else 'not set (free tier)'}",
        f"- **SERP backend**: {config.SERP_BACKEND} ({'configured' if config.SERP_API_KEY or config.TAVILY_API_KEY else 'not configured'})",
        "",
    ]

    with open(report_path, "a", encoding="utf-8") as f:
        f.write("\n".join(extra_lines))


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Related Work Benchmark - Agent 模式评测（搜索增强）"
    )
    parser.add_argument("--input", type=str, required=True, help="benchmark JSONL 路径")
    parser.add_argument("--max-papers", type=int, default=0, help="最多评测论文数，0=全量")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="并发线程数（agent 模式建议 1-2，避免 S2 API 限流）",
    )
    parser.add_argument("--output", type=str, default=None, help="结果输出目录")
    parser.add_argument("--model", type=str, default=config.LLM_MODEL_NAME)
    parser.add_argument(
        "--no-skill",
        action="store_true",
        help="禁用 academic-search + write-related-work skill 注入（用于 ablation）",
    )
    parser.add_argument(
        "--max-turns", type=int, default=config.AGENT_MAX_TURNS,
        help="Agent 最大工具调用循环次数",
    )
    args = parser.parse_args()

    papers = load_benchmark(Path(args.input))
    if args.max_papers > 0:
        papers = papers[:args.max_papers]
    logger.info(f"Agent 模式评测: {len(papers)} 篇论文, 模型: {args.model}")

    config.LLM_MODEL_NAME = args.model
    config.AGENT_MAX_TURNS = args.max_turns
    with_skill = not args.no_skill

    output_dir = Path(args.output) if args.output else (
        config.RESULTS_DIR / (
            f"{args.model}_agent_{'withskill' if with_skill else 'noskill'}_"
            f"{datetime.now():%Y%m%d_%H%M%S}"
        )
    )

    t0 = time.time()
    results = run_agent_evaluation(papers, workers=args.workers, with_skill=with_skill)
    elapsed = time.time() - t0

    generate_agent_report(results, output_dir, args.model, with_skill=with_skill)

    overall = compute_aggregate(results)
    print(f"\n{'='*60}")
    print(f"Agent 评测完成 | 模型: {args.model} | 耗时: {elapsed:.0f}s")
    print(f"论文数: {overall.num_papers} | 失败: {overall.error_count}")
    print(f"Macro Precision: {overall.macro_precision:.4f}")
    print(f"Macro Recall:    {overall.macro_recall:.4f}")
    print(f"Macro F1:        {overall.macro_f1:.4f}")
    print(f"报告: {output_dir / 'report.md'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
