"""Related Work Benchmark 评测主脚本。

给定 benchmark JSONL（由 data_pipeline.py 生成），对每篇论文：
1. 将 title + abstract 喂给 LLM（注入 academic-search + write-related-work skill），
   让模型仅凭参数知识写 Related Work 并列出 citations
2. 从 LLM 输出中提取生成的 citation 标题列表
3. 与 gold citation 标题做 fuzzy matching
4. 计算 precision / recall / F1，生成汇总报告

运行方式:
    python run_eval.py --input data/iclr2026/benchmark.jsonl --max-papers 10 --workers 4

依赖:
    openai, rapidfuzz, tqdm
"""

import argparse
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
from rapidfuzz import fuzz
from tqdm import tqdm

import config
from data_pipeline import PaperRecord, load_benchmark

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class EvalResult:
    """单篇论文的评测结果。"""
    paper_id: str
    venue: str
    title: str
    num_gold: int
    num_generated: int
    num_matched: float
    precision: float
    recall: float
    f1: float
    score_coherence: float = 0.0
    score_critical_analysis: float = 0.0
    score_relevance: float = 0.0
    judge_reason: str = ""
    gold_titles: list[str] = field(default_factory=list)
    generated_titles: list[str] = field(default_factory=list)
    matched_pairs: list[dict] = field(default_factory=list)
    generated_text: str = ""
    error: str = ""


# =============================================================================
# Prompt 构建
# =============================================================================

def _load_skill_file(path: Path) -> str:
    """加载 skill 文件内容，不存在则返回空字符串。"""
    if path.exists():
        return path.read_text(encoding="utf-8")
    logger.warning(f"Skill 文件不存在: {path}")
    return ""


def build_system_prompt() -> str:
    """构建 system prompt：注入 academic-search + write-related-work skill。

    返回:
        完整的 system prompt 文本
    """
    search_skill = _load_skill_file(config.SEARCH_SKILL_PATH)
    write_skill = _load_skill_file(config.WRITE_RW_SKILL_PATH)

    return f"""你是一个学术论文写作专家。你将收到一篇论文的标题和摘要，
你的任务是：基于你的知识，为这篇论文写一段 Related Work。

要求：
1. 仅依赖你的参数知识来回忆相关文献，不需要联网搜索
2. 按照下方的写作规范来组织 Related Work
3. 正文使用 [P1], [P2] 等编号引用
4. 文末必须给出 ## References 列表，**必须严格使用以下格式**：
   [P1] Title: "完整英文原标题" | Authors: 作者列表 | Venue: 会议/期刊 | Year: 年份
   其中「标题」必须是论文的完整英文标题，放在 Title: 后面并用双引号包裹。
5. 引用的论文必须是你确信存在的真实论文，不要编造
6. 只写 Related Work 部分，不要写 Introduction 或 Method
7. 直接输出最终的 Related Work 文本，不要输出你的思考过程或分析步骤

--- 文献调研参考规范 ---
{search_skill}

--- Related Work 写作规范 ---
{write_skill}
"""


def build_user_prompt(title: str, abstract: str) -> str:
    """构建 user prompt。

    参数:
        title: 论文标题
        abstract: 论文摘要

    返回:
        user prompt 文本
    """
    return f"""请为以下论文写 Related Work：

## 论文标题
{title}

## 摘要
{abstract}

请直接输出 Related Work 正文（含 [P1] 引用）和 ## References 列表。"""


# =============================================================================
# LLM 调用
# =============================================================================

def call_llm(system_prompt: str, user_prompt: str) -> str:
    """调用 LLM 获取 Related Work 生成结果。

    参数:
        system_prompt: 系统提示词
        user_prompt: 用户提示词

    返回:
        LLM 生成的文本
    """
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=120.0)
    response = client.chat.completions.create(
        model=config.LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
    )
    return response.choices[0].message.content or ""


# =============================================================================
# 从 LLM 输出中提取 citations
# =============================================================================

def extract_generated_citations(text: str) -> list[str]:
    """从 LLM 生成的 Related Work 输出中提取引用标题。

    解析多种格式的引用条目，提取标题。支持：
      - [P1] Author. Title. Venue, Year.
      - [1] Author. Title. Venue, Year.
      - 1. Author. Title. Venue, Year.
      - - Author. Title. Venue, Year.
      - Author et al. "Title." Venue, Year.

    参数:
        text: LLM 完整输出文本

    返回:
        提取的论文标题列表
    """
    # 定位 References 段
    ref_section = ""
    ref_patterns = [
        r"##\s*References?\s*\n(.*)",
        r"References?\s*\n[-=]*\s*\n(.*)",
        r"\*\*References?\*\*\s*\n(.*)",
        r"#\s*References?\s*\n(.*)",
        r"参考文献\s*\n(.*)",
    ]
    for pattern in ref_patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            ref_section = match.group(1).strip()
            break

    if not ref_section:
        ref_section = text

    titles: list[str] = []

    # 优先使用严格格式匹配: Title: "..."
    strict_pattern = r'Title:\s*["\u201c](.*?)["\u201d]'
    for match in re.finditer(strict_pattern, ref_section, re.IGNORECASE):
        t = match.group(1).strip()
        if t:
            titles.append(t)
            
    if titles:
        return titles
        
    # 兼容没有引号的严格格式: Title: ... | Authors:
    pipe_pattern = r'Title:\s*(.*?)(?=\s*\|\s*Authors:|\n|$)'
    for match in re.finditer(pipe_pattern, ref_section, re.IGNORECASE):
        t = match.group(1).strip().strip('"').strip("'")
        if t:
            titles.append(t)
            
    if titles:
        return titles

    # Pattern 1: [P1], [P2], ... 格式
    pn_pattern = r"\[P\d+\]\s*(.+?)(?=\n\[P\d+\]|\n\n|\Z)"
    for match in re.finditer(pn_pattern, ref_section, re.DOTALL):
        entry = match.group(1).strip()
        entry = re.sub(r"\s+", " ", entry)
        title = _extract_title_from_generated_entry(entry)
        if title:
            titles.append(title)

    if titles:
        return titles

    # Pattern 2: [1], [2], ... 数字编号格式
    num_pattern = r"\[(\d+)\]\s*(.+?)(?=\n\[\d+\]|\n\n|\Z)"
    for match in re.finditer(num_pattern, ref_section, re.DOTALL):
        entry = match.group(2).strip()
        entry = re.sub(r"\s+", " ", entry)
        title = _extract_title_from_generated_entry(entry)
        if title:
            titles.append(title)

    if titles:
        return titles

    # Pattern 3: "1. " 或 "- " 列表格式
    list_pattern = r"(?:^|\n)\s*(?:\d+[\.\)]\s+|-\s+)(.+?)(?=\n\s*(?:\d+[\.\)]\s+|-\s+)|\n\n|\Z)"
    for match in re.finditer(list_pattern, ref_section, re.DOTALL):
        entry = match.group(1).strip()
        entry = re.sub(r"\s+", " ", entry)
        if len(entry) > 20:
            title = _extract_title_from_generated_entry(entry)
            if title:
                titles.append(title)

    # 去重：按归一化标题去重，保留首次出现的原始形式
    seen: set[str] = set()
    deduped: list[str] = []
    for t in titles:
        key = re.sub(r"[^\w]", "", t.lower())
        if key not in seen:
            seen.add(key)
            deduped.append(t)
    return deduped


def _extract_title_from_generated_entry(entry: str) -> Optional[str]:
    """从单条生成的引用条目中提取标题。

    支持多种 LLM 输出格式，按优先级尝试：
    1. 引号包裹: Author. "Title." Venue.
    2. 斜体标记: Author. *Title*. Venue.
    3. 标准 author.title.venue 三段式
    4. Venue 关键词截断

    参数:
        entry: 如 "Author1, Author2. Title of Paper. Venue, 2025."

    返回:
        提取的标题
    """
    # 尝试引号包裹（双引号 / 中文引号）
    quoted = re.search(r'["\u201c](.+?)["\u201d]', entry)
    if quoted and len(quoted.group(1)) > 10:
        return quoted.group(1).strip().rstrip(".,")

    # 尝试斜体 (*title* 或 _title_)
    italic = re.search(r"[*_](.+?)[*_]", entry)
    if italic and len(italic.group(1)) > 10:
        return italic.group(1).strip().rstrip(".,")

    # 标准格式: Author(s). Title. Venue, Year.
    parts = re.split(r"\.\s+", entry)
    if len(parts) >= 3:
        candidate = parts[1].strip()
        if len(candidate) > 15 and not candidate.startswith("and "):
            return candidate.rstrip(".,")

    # 如果只有两段且第二段很长（标题+venue混在一起），尝试用 venue 关键词切分
    if len(parts) == 2 and len(parts[1]) > 30:
        rest = parts[1].strip()
        for kw in [" In ", " Proceedings", " arXiv", " NeurIPS", " ICML", " ICLR",
                    " ACL", " EMNLP", " CVPR", " AAAI", " IJCAI", " NAACL",
                    " IEEE", " Springer", " JMLR", " Nature", " Science"]:
            kw_pos = rest.find(kw)
            if kw_pos > 10:
                return rest[:kw_pos].strip().rstrip(".,")
        # 查找年份模式 ", 20XX" 作为结束
        year_m = re.search(r",\s*\d{4}\b", rest)
        if year_m and year_m.start() > 10:
            return rest[:year_m.start()].strip().rstrip(".,")

    # fallback：跳过作者部分找标题
    dot_pos = entry.find(". ")
    if dot_pos > 0:
        rest = entry[dot_pos + 2:].strip()
        # 跳过仍在作者部分的内容（"and X", "et al.", 短片段）
        while rest and (
            rest.startswith("and ") or
            rest.startswith("et al") or
            len(rest.split(". ", 1)[0]) < 15
        ):
            next_dot = rest.find(". ")
            if next_dot > 0 and next_dot < 20:
                rest = rest[next_dot + 2:].strip()
            else:
                break

        for kw in [" In ", " Proceedings", " arXiv", " NeurIPS", " ICML", " ICLR",
                    " ACL", " EMNLP", " CVPR", " AAAI", " IJCAI", " NAACL",
                    " IEEE", " Springer", " JMLR"]:
            kw_pos = rest.find(kw)
            if kw_pos > 10:
                return rest[:kw_pos].strip().rstrip(".,")

        # 年份前截断
        year_m = re.search(r",\s*\d{4}\b", rest)
        if year_m and year_m.start() > 10:
            return rest[:year_m.start()].strip().rstrip(".,")

        next_dot = rest.find(".")
        if next_dot > 10:
            return rest[:next_dot].strip().rstrip(".,")

    # 极端 fallback: 如果 entry 本身看起来就是标题（无作者格式）
    if len(entry) > 15 and len(entry) < 200 and "." not in entry[5:-5]:
        return entry.strip().rstrip(".,")

    return None


# =============================================================================
# Fuzzy Title Matching
# =============================================================================

def normalize_for_matching(title: str) -> str:
    """归一化标题用于模糊匹配。"""
    title = title.lower().strip()
    title = re.sub(r"[^\w\s]", " ", title)
    title = re.sub(r"\b(a|an|the|of|for|in|on|to|and|with|by|from|is|are|as|at|via|using|towards|based)\b", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def match_citations(
    gold_titles: list[str],
    generated_titles: list[str],
    threshold: int = 65, # 进一步降低硬匹配阈值
) -> tuple[float, list[dict]]:
    """用 fuzzy matching 计算 gold 和 generated citations 的交集。

    【软匹配增强 v2】：
    1. 降低硬匹配阈值到 65（容忍子标题缺失、缩写等）。
    2. 降低软匹配的核心词要求：只要共享 2 个核心词（长度>=4），就给 0.5 分；共享 3 个给 1.0 分。
    3. 引入作者匹配（如果数据里有的话，目前只用标题，所以放宽标题限制）。

    参数:
        gold_titles: gold citation 标题列表
        generated_titles: 生成的 citation 标题列表
        threshold: fuzzy 匹配阈值 (0-100)

    返回:
        (匹配数(float), 匹配对列表[{gold, generated, score, type}])
    """
    if not gold_titles or not generated_titles:
        return 0.0, []

    gold_normalized = [normalize_for_matching(t) for t in gold_titles]
    gen_normalized = [normalize_for_matching(t) for t in generated_titles]

    matched_pairs: list[dict] = []
    used_gold: set[int] = set()
    used_gen: set[int] = set()
    matched_count = 0.0

    # 1. 贪心硬匹配（token_sort_ratio + partial_ratio 双通道）
    scores: list[tuple[float, int, int, str]] = []
    for gi, g_norm in enumerate(gold_normalized):
        for geni, gen_norm in enumerate(gen_normalized):
            tsr = fuzz.token_sort_ratio(g_norm, gen_norm)
            pr = fuzz.partial_ratio(g_norm, gen_norm)

            if g_norm in gen_norm or gen_norm in g_norm:
                if len(g_norm) > 10 and len(gen_norm) > 10:
                    tsr = max(tsr, 85)

            best_score = max(tsr, pr)

            if tsr >= threshold:
                scores.append((tsr, gi, geni, "hard_tsr"))
            elif pr >= 80 and min(len(g_norm), len(gen_norm)) >= 15:
                scores.append((pr, gi, geni, "hard_partial"))

    scores.sort(key=lambda x: -x[0])

    for score, gi, geni, match_type in scores:
        if gi in used_gold or geni in used_gen:
            continue
        used_gold.add(gi)
        used_gen.add(geni)
        matched_count += 1.0
        matched_pairs.append({
            "gold": gold_titles[gi],
            "generated": generated_titles[geni],
            "score": round(score, 1),
            "type": match_type,
        })

    # 2. 软匹配：核心词重叠
    def get_core_words(title: str) -> set[str]:
        return {w for w in title.split() if len(w) >= 4}

    gold_core_words = [get_core_words(t) for t in gold_normalized]

    for geni, gen_norm in enumerate(gen_normalized):
        if geni in used_gen:
            continue

        gen_core = get_core_words(gen_norm)
        if len(gen_core) < 2:
            continue

        best_overlap = 0
        best_gi = -1

        for gi, gold_core in enumerate(gold_core_words):
            if gi in used_gold:
                continue
            overlap = len(gen_core.intersection(gold_core))
            if overlap > best_overlap:
                best_overlap = overlap
                best_gi = gi

        if best_overlap >= 2:
            used_gold.add(best_gi)
            used_gen.add(geni)
            match_score = 1.0 if best_overlap >= 3 else 0.5
            matched_count += match_score
            matched_pairs.append({
                "gold": gold_titles[best_gi],
                "generated": generated_titles[geni],
                "score": best_overlap * 10,
                "type": f"soft (overlap={best_overlap})"
            })

    return matched_count, matched_pairs


# =============================================================================
# LLM-as-a-judge 评估
# =============================================================================

def evaluate_related_work_quality(title: str, abstract: str, generated_text: str, gold_related_work: str = "") -> dict:
    """使用 LLM-as-a-judge 评估生成的 Related Work 写作质量（引入 Ground Truth 进行对比）。"""
    system_prompt = """你是一个极其严格的学术论文 Reviewer。
你需要对比【真实的 Related Work (Ground Truth)】，对一段【自动生成的 Related Work】进行打分（1-5分）。
请从以下三个维度进行严格评估：

1. coherence_score (连贯与组织): 
   - 评估生成文本自身的逻辑连贯性。
   - 1分: 毫无逻辑，或是模型报错/内部思考。
   - 3分: 简单的论文罗列（A做了X，B做了Y），缺乏归纳。
   - 5分: 脉络清晰，按主题/方法进行了高度概括和合理的分类组织。

2. critical_analysis_score (批判与定位): 
   - 对比 Ground Truth，评估其是否准确指出了现有文献的局限性（Gap）。
   - 1分: 完全没有对比，或指出的 Gap 与 Ground Truth 完全不符。
   - 3分: 提到了局限性，但不如 Ground Truth 深刻，或略有偏差。
   - 5分: 深刻、具体地指出了与 Ground Truth 核心一致的 Gap，并自然引出动机。

3. relevance_score (主题相关性与覆盖度): 
   - 对比 Ground Truth，评估生成文本是否覆盖了该领域最核心的研究主题和 Baseline。
   - 1分: 完全跑题，未覆盖 Ground Truth 中的核心主题。
   - 3分: 覆盖了部分主题，但遗漏了 Ground Truth 中的关键流派，或包含大量无关文献。
   - 5分: 完美覆盖了 Ground Truth 中的核心研究主题和关键 Baseline，无冗余。

请返回 JSON 格式，包含上述三个字段（整数 1-5）以及一个 reason 字段（简短的评价理由，必须指出与 Ground Truth 的对比情况）。
注意：请严格只返回 JSON 字符串，不要输出任何其他内容。
"""
    user_prompt = f"""## 目标论文标题
{title}

## 目标论文摘要
{abstract}

## 真实的 Related Work (Ground Truth)
{gold_related_work}

## 自动生成的 Related Work
{generated_text}

请给出评分（JSON格式）。"""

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
            # 尝试使用正则提取 JSON 块
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                content = json_match.group(0)
            else:
                # 尝试清理 markdown json 标签
                content = content.replace("```json", "").replace("```", "").strip()
                
            result = json.loads(content)
            return {
                "coherence_score": float(result.get("coherence_score", 0)),
                "critical_analysis_score": float(result.get("critical_analysis_score", 0)),
                "relevance_score": float(result.get("relevance_score", 0)),
                "reason": result.get("reason", ""),
            }
        except Exception as e:
            logger.warning(f"LLM-as-a-judge 打分失败 (attempt {attempt+1}/5): {e}")
            time.sleep(2)
            
    logger.error("LLM-as-a-judge 打分彻底失败")
    return {"coherence_score": 0.0, "critical_analysis_score": 0.0, "relevance_score": 0.0, "reason": "Failed after retries"}


# =============================================================================
# 评测核心
# =============================================================================

def evaluate_single_paper(
    paper: PaperRecord,
    system_prompt: str,
) -> EvalResult:
    """评测单篇论文。

    参数:
        paper: 论文记录
        system_prompt: 预构建的 system prompt

    返回:
        评测结果
    """
    try:
        user_prompt = build_user_prompt(paper.title, paper.abstract)
        generated_text = call_llm(system_prompt, user_prompt)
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
        judge_scores = evaluate_related_work_quality(paper.title, paper.abstract, generated_text, paper.related_work_text)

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
            generated_text=generated_text,
        )
    except Exception as e:
        logger.error(f"评测 {paper.paper_id} 失败: {e}")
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


def run_evaluation(
    papers: list[PaperRecord],
    workers: int = 1,
) -> list[EvalResult]:
    """批量评测。

    参数:
        papers: 论文记录列表
        workers: 并发线程数

    返回:
        评测结果列表
    """
    system_prompt = build_system_prompt()
    results: list[EvalResult] = []

    if workers <= 1:
        for paper in tqdm(papers, desc="评测进度"):
            results.append(evaluate_single_paper(paper, system_prompt))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_single_paper, paper, system_prompt): paper
                for paper in papers
            }
            for future in tqdm(as_completed(futures), total=len(papers), desc="评测进度"):
                results.append(future.result())

    return results


# =============================================================================
# Metrics 聚合 + 报告
# =============================================================================

@dataclass
class AggregateMetrics:
    """聚合评测指标。"""
    num_papers: int = 0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    avg_gold_citations: float = 0.0
    avg_generated_citations: float = 0.0
    avg_matched: float = 0.0
    avg_score_coherence: float = 0.0
    avg_score_critical_analysis: float = 0.0
    avg_score_relevance: float = 0.0
    error_count: int = 0


def compute_aggregate(results: list[EvalResult]) -> AggregateMetrics:
    """计算聚合指标。

    参数:
        results: 评测结果列表

    返回:
        聚合指标
    """
    valid = [r for r in results if not r.error]
    if not valid:
        return AggregateMetrics()

    return AggregateMetrics(
        num_papers=len(valid),
        macro_precision=round(sum(r.precision for r in valid) / len(valid), 4),
        macro_recall=round(sum(r.recall for r in valid) / len(valid), 4),
        macro_f1=round(sum(r.f1 for r in valid) / len(valid), 4),
        avg_gold_citations=round(sum(r.num_gold for r in valid) / len(valid), 1),
        avg_generated_citations=round(sum(r.num_generated for r in valid) / len(valid), 1),
        avg_matched=round(sum(r.num_matched for r in valid) / len(valid), 1),
        avg_score_coherence=round(sum(r.score_coherence for r in valid) / len(valid), 2),
        avg_score_critical_analysis=round(sum(r.score_critical_analysis for r in valid) / len(valid), 2),
        avg_score_relevance=round(sum(r.score_relevance for r in valid) / len(valid), 2),
        error_count=sum(1 for r in results if r.error),
    )


def compute_bucket_metrics(results: list[EvalResult]) -> dict[str, AggregateMetrics]:
    """按 gold citation 数量分桶计算指标。

    参数:
        results: 评测结果列表

    返回:
        {桶名: 聚合指标} 的字典
    """
    buckets: dict[str, list[EvalResult]] = {
        "3-5": [], "6-10": [], "11-20": [], "20+": [],
    }
    for r in results:
        if r.error:
            continue
        if r.num_gold <= 5:
            buckets["3-5"].append(r)
        elif r.num_gold <= 10:
            buckets["6-10"].append(r)
        elif r.num_gold <= 20:
            buckets["11-20"].append(r)
        else:
            buckets["20+"].append(r)

    return {name: compute_aggregate(items) for name, items in buckets.items() if items}


def generate_report(
    results: list[EvalResult],
    output_dir: Path,
    model_name: str,
) -> None:
    """生成评测报告和详细结果。

    参数:
        results: 评测结果列表
        output_dir: 输出目录
        model_name: 使用的模型名称
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    overall = compute_aggregate(results)
    buckets = compute_bucket_metrics(results)

    # 分 venue 统计
    venues: dict[str, list[EvalResult]] = {}
    for r in results:
        venues.setdefault(r.venue, []).append(r)
    venue_metrics = {v: compute_aggregate(rs) for v, rs in venues.items()}

    # Markdown 报告
    lines = [
        f"# Related Work Benchmark Report",
        f"",
        f"- **模型**: {model_name}",
        f"- **时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **论文总数**: {len(results)}",
        f"- **有效评测**: {overall.num_papers}",
        f"- **评测失败**: {overall.error_count}",
        f"",
        f"## Overall Metrics",
        f"",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Macro Precision | {overall.macro_precision:.4f} |",
        f"| Macro Recall | {overall.macro_recall:.4f} |",
        f"| Macro F1 | {overall.macro_f1:.4f} |",
        f"| Avg Gold Citations | {overall.avg_gold_citations:.1f} |",
        f"| Avg Generated Citations | {overall.avg_generated_citations:.1f} |",
        f"| Avg Matched | {overall.avg_matched:.1f} |",
        f"| **Avg Coherence Score** | **{overall.avg_score_coherence:.2f} / 5.0** |",
        f"| **Avg Critical Analysis** | **{overall.avg_score_critical_analysis:.2f} / 5.0** |",
        f"| **Avg Relevance Score** | **{overall.avg_score_relevance:.2f} / 5.0** |",
        f"",
    ]

    # 分 venue
    if len(venue_metrics) > 1:
        lines.append("## Per-Venue Metrics")
        lines.append("")
        lines.append("| Venue | Papers | Precision | Recall | F1 |")
        lines.append("|---|---:|---:|---:|---:|")
        for venue, m in venue_metrics.items():
            lines.append(f"| {venue} | {m.num_papers} | {m.macro_precision:.4f} | {m.macro_recall:.4f} | {m.macro_f1:.4f} |")
        lines.append("")

    # 分桶
    lines.append("## By Gold Citation Count")
    lines.append("")
    lines.append("| Bucket | Papers | Precision | Recall | F1 | Avg Gold | Avg Gen | Avg Match |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for bucket_name in ["3-5", "6-10", "11-20", "20+"]:
        if bucket_name in buckets:
            m = buckets[bucket_name]
            lines.append(
                f"| {bucket_name} | {m.num_papers} | {m.macro_precision:.4f} "
                f"| {m.macro_recall:.4f} | {m.macro_f1:.4f} "
                f"| {m.avg_gold_citations:.1f} | {m.avg_generated_citations:.1f} | {m.avg_matched:.1f} |"
            )
    lines.append("")

    # Top worst cases (by F1)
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
        lines.append(f"- **Judge Scores**: Coherence={r.score_coherence}, Critical Analysis={r.score_critical_analysis}, Relevance={r.score_relevance}")
        if r.matched_pairs:
            lines.append(f"- Matched pairs:")
            for mp in r.matched_pairs[:5]:
                lines.append(f"  - [{mp['score']}] \"{mp['gold'][:60]}\" <-> \"{mp['generated'][:60]}\"")
        lines.append("")

    # Top best cases
    best_results = sorted(
        [r for r in results if not r.error],
        key=lambda r: -r.f1,
    )
    lines.append("## Best Cases (highest F1)")
    lines.append("")
    for r in best_results[:5]:
        lines.append(f"### {r.paper_id}: {r.title[:80]}")
        lines.append(f"- P={r.precision:.3f} R={r.recall:.3f} F1={r.f1:.3f}")
        lines.append(f"- Gold: {r.num_gold}, Generated: {r.num_generated}, Matched: {r.num_matched}")
        lines.append(f"- **Judge Scores**: Coherence={r.score_coherence}, Critical Analysis={r.score_critical_analysis}, Relevance={r.score_relevance}")
        lines.append(f"- **Judge Reason**: {r.judge_reason}")
        lines.append("")

    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"报告已保存: {report_path}")

    # 详细结果 JSONL
    detail_path = output_dir / "results.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in results:
            d = asdict(r)
            d.pop("generated_text", None)  # 太长，单独存
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    logger.info(f"详细结果已保存: {detail_path}")

    # 生成文本单独存
    gen_dir = output_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        if r.generated_text:
            (gen_dir / f"{r.paper_id}.md").write_text(r.generated_text, encoding="utf-8")

    # 汇总 JSON
    summary = {
        "model": model_name,
        "timestamp": datetime.now().isoformat(),
        "overall": asdict(overall),
        "venue_metrics": {v: asdict(m) for v, m in venue_metrics.items()},
        "bucket_metrics": {b: asdict(m) for b, m in buckets.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Related Work Benchmark 评测")
    parser.add_argument("--input", type=str, required=True, help="benchmark JSONL 路径")
    parser.add_argument("--max-papers", type=int, default=0, help="最多评测论文数，0=全量")
    parser.add_argument("--workers", type=int, default=config.EVAL_WORKERS)
    parser.add_argument("--output", type=str, default=None, help="结果输出目录")
    parser.add_argument("--model", type=str, default=config.LLM_MODEL_NAME)
    args = parser.parse_args()

    papers = load_benchmark(Path(args.input))
    if args.max_papers > 0:
        papers = papers[:args.max_papers]
    logger.info(f"将评测 {len(papers)} 篇论文，模型: {args.model}")

    # 覆盖模型
    config.LLM_MODEL_NAME = args.model

    output_dir = Path(args.output) if args.output else (
        config.RESULTS_DIR / f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}"
    )

    t0 = time.time()
    results = run_evaluation(papers, workers=args.workers)
    elapsed = time.time() - t0

    generate_report(results, output_dir, args.model)

    overall = compute_aggregate(results)
    print(f"\n{'='*60}")
    print(f"评测完成 | 模型: {args.model} | 耗时: {elapsed:.0f}s")
    print(f"论文数: {overall.num_papers} | 失败: {overall.error_count}")
    print(f"Macro Precision: {overall.macro_precision:.4f}")
    print(f"Macro Recall:    {overall.macro_recall:.4f}")
    print(f"Macro F1:        {overall.macro_f1:.4f}")
    print(f"报告: {output_dir / 'report.md'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
