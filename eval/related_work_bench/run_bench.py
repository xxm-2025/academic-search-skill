"""Related Work Benchmark - 统一评测入口。

对比维度: 有/无 academic-search SKILL prompt（两组都有搜索工具）
  - with_skill: 注入 SKILL.md 搜索策略 + write-related-work.md 写作规范
  - no_skill:   只给基本指令 + 工具，不指导搜索策略

支持:
  - 两组 A/B 对比 (--mode with_skill|no_skill|both)
  - 断点续传 (--resume，自动跳过已完成的 paper)
  - 随机采样 (--sample 50)
  - 按 venue 筛选 (--venue "ICLR 2026")
  - 按 gold citation 数量筛选 (--min-gold 5 --max-gold 20)
  - 超时控制 (--timeout 120 单篇超时秒数)
  - Dry run (--dry-run 只打印配置不实际跑)

运行示例:
    # A/B 对比（同时跑有/无 skill）
    python run_bench.py --mode both --sample 20

    # 只跑有 skill 组
    python run_bench.py --mode with_skill --sample 50

    # 断点续传
    python run_bench.py --mode both --resume

    # Dry run 预览
    python run_bench.py --sample 10 --dry-run

依赖:
    openai, rapidfuzz, tqdm, python-dotenv, requests
"""

import argparse
import json
import logging
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from tqdm import tqdm

import config
from data_pipeline import PaperRecord, load_benchmark
from run_eval import (
    EvalResult,
    extract_generated_citations,
    match_citations,
    compute_aggregate,
    generate_report,
    evaluate_related_work_quality,
)
from agent_eval import (
    build_agent_system_prompt,
    build_agent_user_prompt,
    agent_generate,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("run_bench")


# =============================================================================
# 断点续传：加载已完成的 paper_id 集合
# =============================================================================

def load_completed_ids(results_dir: Path) -> set[str]:
    """从已有的 results.jsonl 加载已评测完的 paper_id。

    参数:
        results_dir: 结果目录

    返回:
        已完成的 paper_id 集合
    """
    results_file = results_dir / "results.jsonl"
    if not results_file.exists():
        return set()

    completed: set[str] = set()
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    if not data.get("error"):
                        completed.add(data["paper_id"])
                except json.JSONDecodeError:
                    continue
    return completed


def append_result(results_dir: Path, result: EvalResult) -> None:
    """增量追加一条评测结果到 results.jsonl。

    参数:
        results_dir: 结果目录
        result: 单篇评测结果
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / "results.jsonl"

    d = asdict(result)
    gen_text = d.pop("generated_text", "")

    with open(results_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 生成文本单独存
    if gen_text:
        gen_dir = results_dir / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / f"{result.paper_id}.md").write_text(gen_text, encoding="utf-8")


def load_all_results(results_dir: Path) -> list[EvalResult]:
    """从 results.jsonl 加载全部评测结果。

    参数:
        results_dir: 结果目录

    返回:
        EvalResult 列表
    """
    results_file = results_dir / "results.jsonl"
    if not results_file.exists():
        return []

    results: list[EvalResult] = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    results.append(EvalResult(**data))
                except (json.JSONDecodeError, TypeError):
                    continue
    return results


# =============================================================================
# 评测核心（带超时 + 增量写入）
# =============================================================================

def evaluate_paper(
    paper: PaperRecord,
    system_prompt: str,
    model_name: str,
) -> EvalResult:
    """评测单篇论文（agent 模式，带搜索工具）。

    参数:
        paper: 论文记录
        system_prompt: system prompt（有/无 skill 的差异在这里体现）
        model_name: 模型名

    返回:
        评测结果
    """
    try:
        config.LLM_MODEL_NAME = model_name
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
        judge_scores = evaluate_related_work_quality(paper.title, paper.abstract, generated_text, paper.related_work_text)

        trace_info = (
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
            generated_text=generated_text + trace_info,
        )
    except Exception as e:
        logger.error(f"评测 {paper.paper_id} 失败: {e}")
        return EvalResult(
            paper_id=paper.paper_id,
            venue=paper.venue,
            title=paper.title,
            num_gold=len(paper.gold_citation_titles),
            num_generated=0, num_matched=0,
            precision=0.0, recall=0.0, f1=0.0,
            error=str(e),
        )


# =============================================================================
# 批量评测引擎
# =============================================================================

def run_batch_eval(
    papers: list[PaperRecord],
    with_skill: bool,
    model_name: str,
    results_dir: Path,
    workers: int = 1,
    resume: bool = False,
    timeout: int = 300,
) -> list[EvalResult]:
    """批量评测（支持断点续传和增量写入）。

    参数:
        papers: 待评测论文列表
        with_skill: 是否注入 SKILL prompt
        model_name: 模型名
        results_dir: 结果输出目录
        workers: 并发数
        resume: 是否启用断点续传
        timeout: 单篇超时秒数

    返回:
        全部评测结果（含续传的历史结果）
    """
    # 断点续传：跳过已完成的
    completed_ids: set[str] = set()
    if resume:
        completed_ids = load_completed_ids(results_dir)
        if completed_ids:
            logger.info(f"断点续传: 已完成 {len(completed_ids)} 篇，跳过")

    pending_papers = [p for p in papers if p.paper_id not in completed_ids]
    mode_label = "with_skill" if with_skill else "no_skill"
    logger.info(f"待评测: {len(pending_papers)} 篇 (总 {len(papers)}, 已完成 {len(completed_ids)})")

    if not pending_papers:
        logger.info("所有论文已评测完毕")
        return load_all_results(results_dir)

    # 构建 system prompt（区别仅在此）
    system_prompt = build_agent_system_prompt(with_skill=with_skill)

    # 评测循环
    new_results: list[EvalResult] = []
    failed_count = 0
    consecutive_failures = 0
    MAX_CONSECUTIVE_FAILURES = 10

    if workers <= 1:
        pbar = tqdm(pending_papers, desc=f"{model_name}/{mode_label}")
        for paper in pbar:
            result = evaluate_paper(paper, system_prompt, model_name)
            append_result(results_dir, result)
            new_results.append(result)

            if result.error:
                failed_count += 1
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        f"连续 {MAX_CONSECUTIVE_FAILURES} 次失败，终止评测。"
                        f"可能是 API 配置问题。"
                    )
                    break
            else:
                consecutive_failures = 0
                pbar.set_postfix(
                    P=f"{result.precision:.2f}",
                    R=f"{result.recall:.2f}",
                    F1=f"{result.f1:.2f}",
                    gen=result.num_generated,
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_paper, paper, system_prompt, model_name): paper
                for paper in pending_papers
            }
            pbar = tqdm(total=len(pending_papers), desc=f"{model_name}/{mode_label}")
            for future in as_completed(futures):
                try:
                    result = future.result(timeout=timeout)
                except TimeoutError:
                    paper = futures[future]
                    result = EvalResult(
                        paper_id=paper.paper_id,
                        venue=paper.venue,
                        title=paper.title,
                        num_gold=len(paper.gold_citation_titles),
                        num_generated=0, num_matched=0,
                        precision=0.0, recall=0.0, f1=0.0,
                        error=f"Timeout after {timeout}s",
                    )
                except Exception as e:
                    paper = futures[future]
                    result = EvalResult(
                        paper_id=paper.paper_id,
                        venue=paper.venue,
                        title=paper.title,
                        num_gold=len(paper.gold_citation_titles),
                        num_generated=0, num_matched=0,
                        precision=0.0, recall=0.0, f1=0.0,
                        error=str(e),
                    )

                append_result(results_dir, result)
                new_results.append(result)
                pbar.update(1)
                if not result.error:
                    pbar.set_postfix(F1=f"{result.f1:.2f}")

            pbar.close()

    # 合并历史结果 + 新结果
    all_results = load_all_results(results_dir)
    logger.info(
        f"评测完成: 新增 {len(new_results)} (失败 {failed_count}), "
        f"累计 {len(all_results)}"
    )
    return all_results


# =============================================================================
# 数据筛选
# =============================================================================

def filter_papers(
    papers: list[PaperRecord],
    venue: Optional[str] = None,
    min_gold: int = 0,
    max_gold: int = 0,
    sample: int = 0,
    seed: int = 42,
) -> list[PaperRecord]:
    """按条件筛选和采样 benchmark 论文。

    参数:
        papers: 原始论文列表
        venue: 仅保留特定 venue
        min_gold: gold citation 最少数量
        max_gold: gold citation 最多数量 (0=不限)
        sample: 随机采样数 (0=全量)
        seed: 随机种子

    返回:
        筛选后的论文列表
    """
    # 先过滤掉无效数据（title/abstract 为空或 title=paper_id 的坏记录）
    filtered = [
        p for p in papers
        if p.title and p.abstract and len(p.title) > 10 and len(p.abstract) > 50
    ]
    if len(filtered) < len(papers):
        logger.info(f"过滤无效记录: {len(papers)} → {len(filtered)}")

    if venue:
        filtered = [p for p in filtered if venue.lower() in p.venue.lower()]

    if min_gold > 0:
        filtered = [p for p in filtered if p.num_gold_citations >= min_gold]

    if max_gold > 0:
        filtered = [p for p in filtered if p.num_gold_citations <= max_gold]

    if sample > 0 and sample < len(filtered):
        rng = random.Random(seed)
        filtered = rng.sample(filtered, sample)

    return filtered


# =============================================================================
# CLI
# =============================================================================

def make_output_dir(model_name: str, mode: str, resume: bool = False) -> Path:
    """生成评测结果目录路径。

    参数:
        model_name: 模型名
        mode: with_skill / no_skill
        resume: 是否是续跑模式

    返回:
        结果目录 Path
    """
    safe_model = model_name.replace("/", "_").replace("\\", "_")
    
    if resume:
        # 寻找最近的一个匹配 mode 的目录
        dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_{mode}" in d.name], key=lambda x: x.name, reverse=True)
        if dirs:
            return dirs[0]
            
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return config.RESULTS_DIR / f"{safe_model}_{mode}_{timestamp}"


def main():
    parser = argparse.ArgumentParser(
        description="Related Work Benchmark - 有/无 SKILL 对比评测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # A/B 对比（同时跑有/无 skill，各评 20 篇）
  python run_bench.py --mode both --sample 20

  # 只跑有 skill 组
  python run_bench.py --mode with_skill --sample 50

  # 只跑无 skill 组
  python run_bench.py --mode no_skill --sample 50

  # 断点续传
  python run_bench.py --mode with_skill --resume --output results/glm-5.1_with_skill_20260518

  # ICLR 子集
  python run_bench.py --mode both --venue "ICLR 2026" --sample 30

  # Dry run
  python run_bench.py --mode both --sample 10 --dry-run
        """,
    )

    # 核心参数
    parser.add_argument(
        "--mode", type=str, default="both",
        choices=["with_skill", "no_skill", "both"],
        help="评测模式: with_skill | no_skill | both (A/B 对比)",
    )
    parser.add_argument(
        "--model", type=str, default=config.LLM_MODEL_NAME,
        help=f"模型名 (默认: {config.LLM_MODEL_NAME})",
    )
    parser.add_argument(
        "--input", type=str,
        default=str(config.DATA_DIR / "benchmark_all_v2.jsonl"),
        help="Benchmark JSONL 路径",
    )

    # 筛选参数
    parser.add_argument("--venue", type=str, default=None, help="筛选 venue")
    parser.add_argument("--min-gold", type=int, default=0, help="gold citation 最少数量")
    parser.add_argument("--max-gold", type=int, default=0, help="gold citation 最多数量")
    parser.add_argument("--sample", type=int, default=0, help="随机采样数 (0=全量)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # 执行参数
    parser.add_argument("--workers", type=int, default=1, help="并发数 (默认 1，避免 S2 限流)")
    parser.add_argument("--timeout", type=int, default=300, help="单篇超时(秒)")
    parser.add_argument("--resume", action="store_true", help="断点续传")
    parser.add_argument("--output", type=str, default=None, help="指定结果目录 (单模式 + resume 时用)")

    # Agent 参数
    parser.add_argument("--max-turns", type=int, default=None, help="Agent 最大工具调用循环数")

    # 调试
    parser.add_argument("--dry-run", action="store_true", help="仅打印配置，不实际评测")
    parser.add_argument("--verbose", action="store_true", help="详细日志")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.max_turns:
        config.AGENT_MAX_TURNS = args.max_turns

    # 加载 benchmark
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Benchmark 文件不存在: {input_path}")
        sys.exit(1)

    papers = load_benchmark(input_path)

    # 筛选
    papers = filter_papers(
        papers,
        venue=args.venue,
        min_gold=args.min_gold,
        max_gold=args.max_gold,
        sample=args.sample,
        seed=args.seed,
    )

    if not papers:
        logger.error("筛选后无论文可评测")
        sys.exit(1)

    # 确定要跑哪些组
    modes_to_run: list[str] = []
    if args.mode == "both":
        modes_to_run = ["with_skill", "no_skill"]
    else:
        modes_to_run = [args.mode]

    # Dry run
    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"DRY RUN - 评测配置预览")
        print(f"{'='*60}")
        print(f"对比组:   {modes_to_run}")
        print(f"模型:     {args.model}")
        print(f"论文数:   {len(papers)}")
        print(f"并发数:   {args.workers}")
        print(f"超时:     {args.timeout}s")
        print(f"Max turns:{config.AGENT_MAX_TURNS}")
        print(f"续传:     {args.resume}")
        print(f"数据源:   {input_path}")
        if args.venue:
            print(f"Venue:    {args.venue}")
        if args.sample:
            print(f"采样:     {args.sample} (seed={args.seed})")
        print(f"\n论文 venue 分布:")
        venue_dist: dict[str, int] = {}
        for p in papers:
            venue_dist[p.venue] = venue_dist.get(p.venue, 0) + 1
        for v, c in sorted(venue_dist.items()):
            print(f"  {v}: {c}")
        cite_counts = [p.num_gold_citations for p in papers]
        print(f"\nGold citations: avg={sum(cite_counts)/len(cite_counts):.1f}, "
              f"median={sorted(cite_counts)[len(cite_counts)//2]}, "
              f"range=[{min(cite_counts)}, {max(cite_counts)}]")
        print(f"\n预估单篇耗时: ~2-5min (取决于 S2 API 响应)")
        print(f"预估总耗时:   ~{len(papers) * 3 * len(modes_to_run)}min")
        print(f"{'='*60}")
        return

    # 逐组评测
    all_summaries: list[dict] = []
    t0_total = time.time()

    for mode in modes_to_run:
        with_skill = (mode == "with_skill")
        mode_label = "有SKILL" if with_skill else "无SKILL"

        print(f"\n{'='*60}")
        print(f"开始评测: {args.model} [{mode_label}]")
        print(f"论文数: {len(papers)} | 并发: {args.workers} | 超时: {args.timeout}s")
        print(f"{'='*60}\n")

        # 确定输出目录
        if args.output and len(modes_to_run) == 1:
            output_dir = Path(args.output)
        else:
            output_dir = make_output_dir(args.model, mode, args.resume)

        t0 = time.time()
        results = run_batch_eval(
            papers=papers,
            with_skill=with_skill,
            model_name=args.model,
            results_dir=output_dir,
            workers=args.workers,
            resume=args.resume,
            timeout=args.timeout,
        )
        elapsed = time.time() - t0

        # 生成报告
        generate_report(results, output_dir, f"{args.model}_{mode}")

        overall = compute_aggregate(results)
        print(f"\n{'─'*50}")
        print(f"  {args.model} [{mode_label}] | {elapsed:.0f}s")
        print(f"  Papers: {overall.num_papers} | Errors: {overall.error_count}")
        print(f"  Precision: {overall.macro_precision:.4f}")
        print(f"  Recall:    {overall.macro_recall:.4f}")
        print(f"  F1:        {overall.macro_f1:.4f}")
        print(f"  Report:    {output_dir / 'report.md'}")
        print(f"{'─'*50}")

        all_summaries.append({
            "model": args.model,
            "mode": mode,
            "with_skill": with_skill,
            "output_dir": str(output_dir),
            "elapsed_s": round(elapsed, 1),
            "num_papers": overall.num_papers,
            "errors": overall.error_count,
            "precision": overall.macro_precision,
            "recall": overall.macro_recall,
            "f1": overall.macro_f1,
        })

    # A/B 汇总
    total_elapsed = time.time() - t0_total
    if len(modes_to_run) > 1:
        print(f"\n{'='*60}")
        print(f"A/B 对比完成 | 模型: {args.model} | 总耗时: {total_elapsed:.0f}s")
        print(f"{'='*60}")
        print(f"\n{'Group':<15} {'P':>10} {'R':>10} {'F1':>10} {'Papers':>8} {'Errors':>8}")
        print(f"{'─'*65}")
        for s in all_summaries:
            label = "有 SKILL" if s["with_skill"] else "无 SKILL"
            print(
                f"{label:<15} "
                f"{s['precision']:>10.4f} {s['recall']:>10.4f} {s['f1']:>10.4f} "
                f"{s['num_papers']:>8} {s['errors']:>8}"
            )
        print(f"{'─'*65}")

        # 计算提升幅度
        if len(all_summaries) == 2:
            skill_f1 = all_summaries[0]["f1"]
            noskill_f1 = all_summaries[1]["f1"]
            if noskill_f1 > 0:
                lift = (skill_f1 - noskill_f1) / noskill_f1 * 100
                print(f"\nSKILL 提升: F1 {noskill_f1:.4f} → {skill_f1:.4f} ({lift:+.1f}%)")
            else:
                print(f"\nSKILL: F1 {skill_f1:.4f} vs 无SKILL: F1 {noskill_f1:.4f}")

    # 保存汇总
    summary_path = config.RESULTS_DIR / f"ab_comparison_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n对比结果: {summary_path}")


if __name__ == "__main__":
    main()
