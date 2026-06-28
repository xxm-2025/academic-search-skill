"""Related Work Benchmark - 多会议统一数据构建。

从多个 AI 顶会收集论文，统一处理为 benchmark JSONL 格式。
支持的数据源：
  - ICLR 2026 (HuggingFace: davidheineman/iclr-2026)
  - ICML 2026 (OpenReview API)
  - NeurIPS 2025 (OpenReview API)
  - ACL 2025 (OpenReview API)
  - 任意 OpenReview 会议 (通过 --venue-id 自定义)

目标：合计 300+ 篇论文的 benchmark 数据集。

运行方式:
    # 全量构建（所有配置会议）
    python build_all.py

    # 仅特定会议
    python build_all.py --venues "ICLR 2026" "ICML 2026"

    # 自定义 OpenReview 会议
    python build_all.py --custom-venue-id "AAAI.org/2026/Conference" --custom-venue-name "AAAI 2026" --custom-venue-match "AAAI"

输出:
    data/benchmark_all.jsonl  (合并所有会议)
    data/<venue>/benchmark.jsonl  (每个会议单独)
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

from tqdm import tqdm

import config
from data_pipeline import (
    PaperRecord,
    download_pdf,
    extract_text_from_pdf,
    split_into_sections,
    find_related_work_section,
    find_references_section,
    extract_gold_citations,
    save_benchmark,
    load_benchmark,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# 通用 OpenReview 数据采集
# =============================================================================

def fetch_openreview_papers(
    venue_id: str,
    venue_match: str,
    max_fetch: int = 0,
) -> list[dict]:
    """从 OpenReview API 获取指定会议的 accepted papers 元数据。

    参数:
        venue_id: OpenReview venue ID (如 'ICML.cc/2026/Conference')
        venue_match: 在 venue 字段中匹配的关键词 (如 'ICML')
        max_fetch: 最多获取数，0=全量

    返回:
        [{id, title, abstract, pdf_url}, ...]
    """
    import openreview

    client = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net")
    logger.info(f"从 OpenReview 获取 {venue_id} ...")

    try:
        submissions = list(client.get_all_notes(
            invitation=f"{venue_id}/-/Submission",
            details="directReplies",
        ))
    except Exception as e:
        logger.error(f"OpenReview API 获取 {venue_id} 失败: {e}")
        logger.info("尝试不带 invitation 后缀...")
        try:
            submissions = list(client.get_all_notes(
                content={"venue": {"value": venue_match}},
            ))
        except Exception as e2:
            logger.error(f"备选方式也失败: {e2}")
            return []

    logger.info(f"获取到 {len(submissions)} 个 submissions")

    accepted = []
    for note in submissions:
        content = note.content or {}

        # 判断是否被接收：检查 venue 字段
        venue_str = ""
        venue_val = content.get("venue", {})
        if isinstance(venue_val, dict):
            venue_str = str(venue_val.get("value", ""))
        elif venue_val:
            venue_str = str(venue_val)

        if venue_match.upper() not in venue_str.upper():
            # 也检查 decision 字段
            decision_val = content.get("decision", {})
            decision_str = ""
            if isinstance(decision_val, dict):
                decision_str = str(decision_val.get("value", ""))
            elif decision_val:
                decision_str = str(decision_val)

            if "accept" not in decision_str.lower():
                continue

        title_val = content.get("title", {})
        title = str(title_val.get("value", "")) if isinstance(title_val, dict) else str(title_val or "")
        title = title.strip()

        abstract_val = content.get("abstract", {})
        abstract = str(abstract_val.get("value", "")) if isinstance(abstract_val, dict) else str(abstract_val or "")
        abstract = abstract.strip()

        if not title or not abstract:
            continue

        pdf_url = f"https://openreview.net/pdf?id={note.id}"

        accepted.append({
            "id": note.id,
            "title": title,
            "abstract": abstract,
            "pdf_url": pdf_url,
        })

        if max_fetch > 0 and len(accepted) >= max_fetch:
            break

    logger.info(f"筛选出 {len(accepted)} 篇 accepted papers ({venue_id})")
    return accepted


def build_venue_benchmark(
    venue_name: str,
    papers_metadata: list[dict],
    pdf_dir: Path,
    max_papers: int = 0,
) -> list[PaperRecord]:
    """对一批论文元数据执行 PDF 下载 → 解析 → gold citation 提取。

    参数:
        venue_name: 会议名称 (如 'ICML 2026')
        papers_metadata: [{id, title, abstract, pdf_url}, ...]
        pdf_dir: PDF 缓存目录
        max_papers: 最多处理数，0=全量

    返回:
        PaperRecord 列表
    """
    pdf_dir.mkdir(parents=True, exist_ok=True)

    records: list[PaperRecord] = []
    skipped = {"download_fail": 0, "parse_fail": 0, "no_rw": 0, "no_refs": 0, "few_cites": 0}

    for paper in tqdm(papers_metadata, desc=f"处理 {venue_name}"):
        if max_papers > 0 and len(records) >= max_papers:
            break

        pdf_path = pdf_dir / f"{paper['id']}.pdf"
        if not download_pdf(paper["pdf_url"], pdf_path):
            skipped["download_fail"] += 1
            continue

        try:
            full_text = extract_text_from_pdf(pdf_path)
        except Exception as e:
            logger.debug(f"PDF 解析失败 {paper['id']}: {e}")
            skipped["parse_fail"] += 1
            continue

        sections = split_into_sections(full_text)

        rw_result = find_related_work_section(sections)
        if not rw_result:
            skipped["no_rw"] += 1
            continue
        rw_name, rw_text = rw_result

        ref_text = find_references_section(sections)
        if not ref_text:
            skipped["no_refs"] += 1
            continue

        gold_titles = extract_gold_citations(rw_text, ref_text)
        if len(gold_titles) < config.MIN_CITATIONS_IN_RW:
            skipped["few_cites"] += 1
            continue

        records.append(PaperRecord(
            paper_id=paper["id"],
            venue=venue_name,
            title=paper["title"],
            abstract=paper["abstract"],
            related_work_text=rw_text,
            gold_citation_titles=gold_titles,
            num_gold_citations=len(gold_titles),
            related_work_section_name=rw_name,
        ))

        time.sleep(0.2)

    logger.info(f"{venue_name}: 成功 {len(records)} 篇, 跳过 {json.dumps(skipped)}")
    return records


# =============================================================================
# ICLR 数据（通过 HuggingFace）
# =============================================================================

def build_iclr_benchmark(max_papers: int = 0) -> list[PaperRecord]:
    """构建 ICLR 2026 benchmark（使用现有 data_pipeline）。

    参数:
        max_papers: 最多处理数

    返回:
        PaperRecord 列表
    """
    cache_path = config.DATA_DIR / "iclr2026" / "benchmark.jsonl"

    # 如果已有缓存且数量足够，直接加载
    if cache_path.exists():
        existing = load_benchmark(cache_path)
        if max_papers > 0 and len(existing) >= max_papers:
            return existing[:max_papers] if max_papers > 0 else existing
        if max_papers == 0 and len(existing) >= 100:
            logger.info(f"ICLR 2026: 使用缓存 {len(existing)} 篇")
            return existing

    # 重新构建
    from data_pipeline import load_iclr_papers
    records = load_iclr_papers(max_papers=max_papers)
    save_benchmark(records, cache_path)
    return records


# =============================================================================
# OpenReview 会议构建
# =============================================================================

def build_openreview_venue(
    venue_name: str,
    venue_id: str,
    venue_match: str,
    max_papers: int = 0,
) -> list[PaperRecord]:
    """从 OpenReview 构建指定会议的 benchmark。

    参数:
        venue_name: 显示名称 (如 'ICML 2026')
        venue_id: OpenReview venue ID
        venue_match: venue 字段匹配关键词
        max_papers: 最多处理数

    返回:
        PaperRecord 列表
    """
    slug = venue_name.lower().replace(" ", "")
    cache_path = config.DATA_DIR / slug / "benchmark.jsonl"
    pdf_dir = config.DATA_DIR / slug / "pdfs"

    if cache_path.exists():
        existing = load_benchmark(cache_path)
        if max_papers > 0 and len(existing) >= max_papers:
            return existing[:max_papers]
        if max_papers == 0 and len(existing) >= 50:
            logger.info(f"{venue_name}: 使用缓存 {len(existing)} 篇")
            return existing

    fetch_limit = max_papers * 5 if max_papers > 0 else 0
    papers_meta = fetch_openreview_papers(venue_id, venue_match, max_fetch=fetch_limit)

    if not papers_meta:
        logger.warning(f"{venue_name}: 未获取到论文数据，跳过")
        return []

    records = build_venue_benchmark(venue_name, papers_meta, pdf_dir, max_papers=max_papers)
    if records:
        save_benchmark(records, cache_path)
    return records


# =============================================================================
# 合并 + 统计
# =============================================================================

def merge_and_save(
    all_records: list[PaperRecord],
    output_path: Path,
) -> None:
    """合并所有会议的数据并保存。

    参数:
        all_records: 所有 PaperRecord
        output_path: 输出文件路径
    """
    # 按 paper_id 去重
    seen: set[str] = set()
    deduped: list[PaperRecord] = []
    for r in all_records:
        if r.paper_id not in seen:
            seen.add(r.paper_id)
            deduped.append(r)

    save_benchmark(deduped, output_path)

    # 打印统计
    venue_counts: dict[str, int] = {}
    cite_counts: list[int] = []
    for r in deduped:
        venue_counts[r.venue] = venue_counts.get(r.venue, 0) + 1
        cite_counts.append(r.num_gold_citations)

    print(f"\n{'='*60}")
    print(f"Benchmark 数据集统计")
    print(f"{'='*60}")
    print(f"总论文数: {len(deduped)}")
    for venue, count in sorted(venue_counts.items()):
        print(f"  {venue}: {count}")
    if cite_counts:
        print(f"Gold citations 均值: {sum(cite_counts)/len(cite_counts):.1f}")
        print(f"Gold citations 中位数: {sorted(cite_counts)[len(cite_counts)//2]}")
        print(f"Gold citations 范围: [{min(cite_counts)}, {max(cite_counts)}]")
    print(f"输出: {output_path}")
    print(f"{'='*60}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="多会议 benchmark 数据统一构建")
    parser.add_argument(
        "--venues", nargs="*", default=None,
        help="要构建的会议列表，如 'ICLR 2026' 'ICML 2026'。不指定则构建全部。",
    )
    parser.add_argument(
        "--max-papers-per-venue", type=int, default=0,
        help="每个会议最多处理数，0=全量",
    )
    parser.add_argument(
        "--output", type=str,
        default=str(config.DATA_DIR / "benchmark_all.jsonl"),
        help="合并输出路径",
    )
    parser.add_argument(
        "--custom-venue-id", type=str, default=None,
        help="自定义 OpenReview venue ID",
    )
    parser.add_argument("--custom-venue-name", type=str, default=None)
    parser.add_argument("--custom-venue-match", type=str, default=None)
    args = parser.parse_args()

    all_records: list[PaperRecord] = []
    target_venues = args.venues or list(config.OPENREVIEW_VENUES.keys())

    for venue_name in target_venues:
        venue_cfg = config.OPENREVIEW_VENUES.get(venue_name)
        if not venue_cfg:
            logger.warning(f"未知会议 '{venue_name}'，跳过")
            continue

        logger.info(f"\n{'='*40}\n构建 {venue_name}\n{'='*40}")

        if venue_cfg["source"] == "huggingface":
            records = build_iclr_benchmark(max_papers=args.max_papers_per_venue)
        elif venue_cfg["source"] == "openreview":
            records = build_openreview_venue(
                venue_name=venue_name,
                venue_id=venue_cfg["venue_id"],
                venue_match=venue_cfg["venue_match"],
                max_papers=args.max_papers_per_venue,
            )
        else:
            logger.warning(f"未知数据源 '{venue_cfg['source']}'")
            continue

        all_records.extend(records)
        logger.info(f"{venue_name}: {len(records)} 篇 (累计 {len(all_records)})")

    # 自定义会议
    if args.custom_venue_id and args.custom_venue_name:
        logger.info(f"\n构建自定义会议: {args.custom_venue_name}")
        records = build_openreview_venue(
            venue_name=args.custom_venue_name,
            venue_id=args.custom_venue_id,
            venue_match=args.custom_venue_match or args.custom_venue_name.split()[0],
            max_papers=args.max_papers_per_venue,
        )
        all_records.extend(records)

    if not all_records:
        logger.error("未获取到任何论文数据！")
        return

    merge_and_save(all_records, Path(args.output))


if __name__ == "__main__":
    main()
