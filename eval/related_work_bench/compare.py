"""Related Work Benchmark - 多实验结果对比与 Leaderboard 生成。

功能:
  - 扫描 results/ 下所有实验目录
  - 生成多模型/多模式对比表（Markdown + LaTeX）
  - 按 venue / citation-count bucket 分维度对比
  - 统计显著性测试（bootstrap confidence interval）
  - 输出统一的 leaderboard

运行方式:
    # 对比所有实验
    python compare.py

    # 只对比特定实验
    python compare.py --dirs results/gpt-4o_20260518 results/glm-5.1_20260518

    # 输出 LaTeX 表格
    python compare.py --latex

    # 按 F1 排序
    python compare.py --sort-by f1

依赖:
    无额外依赖（仅标准库 + 已有的 rapidfuzz）
"""

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class ExperimentSummary:
    """一次实验的摘要信息。"""
    name: str
    model: str
    mode: str
    timestamp: str
    dir_path: str
    num_papers: int
    errors: int
    precision: float
    recall: float
    f1: float
    avg_gold: float
    avg_gen: float
    avg_matched: float
    avg_score_coherence: float
    avg_score_critical_analysis: float
    avg_score_relevance: float
    venue_metrics: dict[str, dict] = None
    bucket_metrics: dict[str, dict] = None

    def __post_init__(self):
        if self.venue_metrics is None:
            self.venue_metrics = {}
        if self.bucket_metrics is None:
            self.bucket_metrics = {}


# =============================================================================
# 扫描结果目录
# =============================================================================

def scan_experiments(results_dir: Path, specific_dirs: Optional[list[str]] = None) -> list[ExperimentSummary]:
    """扫描 results/ 下的所有实验目录。

    参数:
        results_dir: 结果根目录
        specific_dirs: 指定的目录列表（None=全扫描）

    返回:
        按 F1 降序排列的实验摘要列表
    """
    experiments: list[ExperimentSummary] = []

    if specific_dirs:
        dirs = [Path(d) for d in specific_dirs]
    else:
        if not results_dir.exists():
            return []
        dirs = [d for d in results_dir.iterdir() if d.is_dir()]

    for exp_dir in dirs:
        summary_file = exp_dir / "summary.json"
        if not summary_file.exists():
            continue

        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        model_raw = data.get("model", exp_dir.name)
        # 解析 model 和 mode
        if "_agent" in model_raw:
            model = model_raw.replace("_agent", "")
            mode = "agent"
        else:
            model = model_raw
            mode = "baseline"

        overall = data.get("overall", {})

        experiments.append(ExperimentSummary(
            name=exp_dir.name,
            model=model,
            mode=mode,
            timestamp=data.get("timestamp", ""),
            dir_path=str(exp_dir),
            num_papers=overall.get("num_papers", 0),
            errors=overall.get("error_count", 0),
            precision=overall.get("macro_precision", 0.0),
            recall=overall.get("macro_recall", 0.0),
            f1=overall.get("macro_f1", 0.0),
            avg_gold=overall.get("avg_gold_citations", 0.0),
            avg_gen=overall.get("avg_generated_citations", 0.0),
            avg_matched=overall.get("avg_matched", 0.0),
            avg_score_coherence=overall.get("avg_score_coherence", 0.0),
            avg_score_critical_analysis=overall.get("avg_score_critical_analysis", 0.0),
            avg_score_relevance=overall.get("avg_score_relevance", 0.0),
            venue_metrics=data.get("venue_metrics", {}),
            bucket_metrics=data.get("bucket_metrics", {}),
        ))

    experiments.sort(key=lambda e: -e.f1)
    return experiments


# =============================================================================
# Bootstrap Confidence Interval
# =============================================================================

def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """计算 bootstrap confidence interval。

    参数:
        values: 观测值列表
        n_bootstrap: bootstrap 重抽样次数
        confidence: 置信水平
        seed: 随机种子

    返回:
        (mean, ci_lower, ci_upper)
    """
    if not values:
        return 0.0, 0.0, 0.0

    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []

    for _ in range(n_bootstrap):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    alpha = 1 - confidence
    lo_idx = int(n_bootstrap * alpha / 2)
    hi_idx = int(n_bootstrap * (1 - alpha / 2))

    return sum(values) / n, means[lo_idx], means[hi_idx]


def load_per_paper_metrics(exp_dir: Path) -> list[dict]:
    """加载单篇论文级别的评测结果。

    参数:
        exp_dir: 实验目录

    返回:
        结果字典列表
    """
    results_file = exp_dir / "results.jsonl"
    if not results_file.exists():
        return []

    results: list[dict] = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return results


# =============================================================================
# 报告生成
# =============================================================================

def generate_comparison_report(
    experiments: list[ExperimentSummary],
    output_path: Optional[Path] = None,
    latex: bool = False,
    sort_by: str = "f1",
    show_ci: bool = False,
) -> str:
    """生成多实验对比报告。

    参数:
        experiments: 实验摘要列表
        output_path: 输出文件路径 (None=仅打印)
        latex: 是否生成 LaTeX 表格
        sort_by: 排序字段 (f1 | precision | recall)
        show_ci: 是否显示 95% CI

    返回:
        报告文本
    """
    if not experiments:
        return "No experiments found."

    # 排序
    sort_key = {"f1": "f1", "precision": "precision", "recall": "recall"}.get(sort_by, "f1")
    experiments.sort(key=lambda e: -getattr(e, sort_key))

    lines: list[str] = []

    # Header
    lines.append("# Related Work Benchmark - Leaderboard")
    lines.append("")
    lines.append(f"排序依据: {sort_by.upper()} (降序)")
    lines.append("")

    # Main table
    lines.append("## Overall")
    lines.append("")
    lines.append("| # | Model | Mode | Papers | P | R | F1 | Coh. | Crit. | Rel. | Errors |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for i, e in enumerate(experiments, 1):
        best_marker = " **" if i == 1 else ""
        end_marker = "**" if i == 1 else ""
        lines.append(
            f"| {i} | {best_marker}{e.model}{end_marker} | {e.mode} | {e.num_papers} "
            f"| {e.precision:.4f} | {e.recall:.4f} | {best_marker}{e.f1:.4f}{end_marker} "
            f"| {e.avg_score_coherence:.2f} | {e.avg_score_critical_analysis:.2f} | {e.avg_score_relevance:.2f} | {e.errors} |"
        )
    lines.append("")

    # Per-venue comparison (if multiple venues exist)
    all_venues: set[str] = set()
    for e in experiments:
        all_venues.update(e.venue_metrics.keys())

    if len(all_venues) > 1:
        lines.append("## Per-Venue Breakdown")
        lines.append("")
        for venue in sorted(all_venues):
            lines.append(f"### {venue}")
            lines.append("")
            lines.append("| Model | Mode | Papers | P | R | F1 |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for e in experiments:
                vm = e.venue_metrics.get(venue, {})
                if vm:
                    lines.append(
                        f"| {e.model} | {e.mode} | {vm.get('num_papers', 0)} "
                        f"| {vm.get('macro_precision', 0):.4f} "
                        f"| {vm.get('macro_recall', 0):.4f} "
                        f"| {vm.get('macro_f1', 0):.4f} |"
                    )
            lines.append("")

    # Bucket comparison
    all_buckets = ["3-5", "6-10", "11-20", "20+"]
    has_bucket_data = any(e.bucket_metrics for e in experiments)

    if has_bucket_data:
        lines.append("## By Gold Citation Count")
        lines.append("")
        lines.append("| Model | Mode | Bucket | Papers | P | R | F1 |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for e in experiments:
            for bucket in all_buckets:
                bm = e.bucket_metrics.get(bucket, {})
                if bm and bm.get("num_papers", 0) > 0:
                    lines.append(
                        f"| {e.model} | {e.mode} | {bucket} | {bm['num_papers']} "
                        f"| {bm.get('macro_precision', 0):.4f} "
                        f"| {bm.get('macro_recall', 0):.4f} "
                        f"| {bm.get('macro_f1', 0):.4f} |"
                    )
        lines.append("")

    # LaTeX table
    if latex:
        lines.append("## LaTeX Table")
        lines.append("")
        lines.append("```latex")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Related Work Generation: Citation Recall Evaluation}")
        lines.append("\\label{tab:rw-bench}")
        lines.append("\\begin{tabular}{llccc}")
        lines.append("\\toprule")
        lines.append("Model & Mode & Precision & Recall & F1 \\\\")
        lines.append("\\midrule")
        for e in experiments:
            lines.append(
                f"{e.model} & {e.mode} & "
                f"{e.precision:.4f} & {e.recall:.4f} & {e.f1:.4f} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        lines.append("```")
        lines.append("")

    # Metadata
    lines.append("## Experiment Details")
    lines.append("")
    for e in experiments:
        lines.append(f"- **{e.model}** ({e.mode}): {e.dir_path} | {e.timestamp}")
    lines.append("")

    report = "\n".join(lines)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


# =============================================================================
# Paper-level 对比（诊断用）
# =============================================================================

def compare_paper_level(
    exp_dirs: list[Path],
    paper_ids: Optional[list[str]] = None,
    top_diff: int = 10,
) -> str:
    """论文级别对比，找出模型间差异最大的论文。

    参数:
        exp_dirs: 实验目录列表（至少 2 个）
        paper_ids: 指定对比的 paper_id（None=自动找差异最大的）
        top_diff: 输出差异最大的前 N 篇

    返回:
        对比报告文本
    """
    if len(exp_dirs) < 2:
        return "需要至少 2 个实验目录进行对比"

    # 加载每个实验的 per-paper 结果
    exp_results: list[tuple[str, dict[str, dict]]] = []
    for exp_dir in exp_dirs:
        papers = load_per_paper_metrics(exp_dir)
        paper_map = {p["paper_id"]: p for p in papers}
        exp_results.append((exp_dir.name, paper_map))

    # 找共同评测的 paper_ids
    common_ids = set(exp_results[0][1].keys())
    for _, pm in exp_results[1:]:
        common_ids &= set(pm.keys())

    if not common_ids:
        return "两个实验没有共同评测的论文"

    # 计算 F1 差异
    name_a, map_a = exp_results[0]
    name_b, map_b = exp_results[1]

    diffs: list[tuple[str, float, float, float]] = []
    for pid in common_ids:
        f1_a = map_a[pid].get("f1", 0.0)
        f1_b = map_b[pid].get("f1", 0.0)
        diffs.append((pid, f1_a, f1_b, abs(f1_a - f1_b)))

    diffs.sort(key=lambda x: -x[3])

    lines = [
        f"# Paper-Level Comparison: {name_a} vs {name_b}",
        f"",
        f"共同论文: {len(common_ids)}",
        f"",
        f"## Top {top_diff} 差异最大的论文",
        f"",
        f"| Paper ID | {name_a} F1 | {name_b} F1 | Diff |",
        f"|---|---:|---:|---:|",
    ]

    for pid, f1_a, f1_b, diff in diffs[:top_diff]:
        title_a = map_a[pid].get("title", "")[:50]
        lines.append(f"| {pid} ({title_a}) | {f1_a:.3f} | {f1_b:.3f} | {diff:.3f} |")

    lines.append("")

    # 总体对比
    f1_list_a = [map_a[pid].get("f1", 0.0) for pid in common_ids]
    f1_list_b = [map_b[pid].get("f1", 0.0) for pid in common_ids]
    avg_a = sum(f1_list_a) / len(f1_list_a)
    avg_b = sum(f1_list_b) / len(f1_list_b)

    wins_a = sum(1 for pid in common_ids if map_a[pid].get("f1", 0) > map_b[pid].get("f1", 0))
    wins_b = sum(1 for pid in common_ids if map_b[pid].get("f1", 0) > map_a[pid].get("f1", 0))
    ties = len(common_ids) - wins_a - wins_b

    lines.extend([
        "## Summary",
        "",
        f"| Metric | {name_a} | {name_b} |",
        f"|---|---:|---:|",
        f"| Avg F1 | {avg_a:.4f} | {avg_b:.4f} |",
        f"| Wins | {wins_a} | {wins_b} |",
        f"| Ties | {ties} | {ties} |",
    ])

    return "\n".join(lines)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="多实验结果对比与 Leaderboard")
    parser.add_argument(
        "--dirs", nargs="*", default=None,
        help="指定实验目录（不指定则扫描 results/ 下全部）",
    )
    parser.add_argument("--sort-by", choices=["f1", "precision", "recall"], default="f1")
    parser.add_argument("--latex", action="store_true", help="生成 LaTeX 表格")
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出 Markdown 文件路径 (不指定则仅打印)",
    )
    parser.add_argument(
        "--paper-compare", nargs=2, metavar="DIR",
        help="两个实验目录的论文级别对比",
    )
    args = parser.parse_args()

    # 论文级别对比
    if args.paper_compare:
        report = compare_paper_level(
            [Path(d) for d in args.paper_compare]
        )
        print(report)
        return

    # 扫描实验
    experiments = scan_experiments(config.RESULTS_DIR, specific_dirs=args.dirs)

    if not experiments:
        print("未找到任何实验结果。请先运行 run_bench.py 或 run_eval.py 进行评测。")
        sys.exit(1)

    # 生成报告
    output_path = Path(args.output) if args.output else None
    report = generate_comparison_report(
        experiments,
        output_path=output_path,
        latex=args.latex,
        sort_by=args.sort_by,
    )

    print(report)
    if output_path:
        print(f"\n报告已保存: {output_path}")


if __name__ == "__main__":
    main()
