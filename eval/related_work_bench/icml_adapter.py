"""ICML 2026 数据采集适配器。

通过 OpenReview API 获取 ICML 2026 accepted papers，
下载 PDF 后用 PyMuPDF 解析（与 ICLR 相同方式），
输出与 ICLR 数据相同格式的 benchmark JSONL。

前置依赖:
    pip install openreview-py pymupdf

运行方式:
    python icml_adapter.py [--max-papers 100] [--output data/icml2026/benchmark.jsonl]
"""

import argparse
import json
import logging
import time
from pathlib import Path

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
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ICML_VENUE_ID = "ICML.cc/2026/Conference"
PDF_DIR = config.DATA_DIR / "icml2026" / "pdfs"


def _get_content_value(content: dict, key: str) -> str:
    """安全地从 OpenReview content dict 中提取值。"""
    val = content.get(key, {})
    if isinstance(val, dict):
        return str(val.get("value", ""))
    return str(val) if val else ""


def fetch_accepted_papers(max_papers: int = 0) -> list[dict]:
    """从 OpenReview 获取 ICML 2026 accepted papers 元数据。

    参数:
        max_papers: 最多获取的论文数，0 表示全量

    返回:
        [{id, title, abstract, pdf_url}, ...]
    """
    import openreview

    client = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net")
    logger.info(f"从 OpenReview 获取 {ICML_VENUE_ID} 的 submissions ...")

    submissions = list(client.get_all_notes(
        invitation=f"{ICML_VENUE_ID}/-/Submission",
        details="directReplies",
    ))
    logger.info(f"获取到 {len(submissions)} 个 submissions")

    accepted = []
    for note in submissions:
        content = note.content or {}
        venue_str = _get_content_value(content, "venue")
        if "ICML" not in venue_str.upper():
            continue

        title = _get_content_value(content, "title").strip()
        abstract = _get_content_value(content, "abstract").strip()
        if not title or not abstract:
            continue

        pdf_url = f"https://openreview.net/pdf?id={note.id}"

        accepted.append({
            "id": note.id,
            "title": title,
            "abstract": abstract,
            "pdf_url": pdf_url,
        })

        if max_papers > 0 and len(accepted) >= max_papers:
            break

    logger.info(f"筛选出 {len(accepted)} 篇 accepted papers")
    return accepted


def build_icml_benchmark(max_papers: int = 0) -> list[PaperRecord]:
    """构建 ICML 2026 benchmark 数据集。

    参数:
        max_papers: 最多处理论文数

    返回:
        PaperRecord 列表
    """
    fetch_limit = max_papers * 5 if max_papers > 0 else 0
    papers = fetch_accepted_papers(max_papers=fetch_limit)

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    records: list[PaperRecord] = []
    skipped = {"download_fail": 0, "parse_fail": 0, "no_rw": 0, "no_refs": 0, "few_cites": 0}

    for paper in tqdm(papers, desc="处理 ICML 2026 论文"):
        if max_papers > 0 and len(records) >= max_papers:
            break

        pdf_path = PDF_DIR / f"{paper['id']}.pdf"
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
            venue="ICML 2026",
            title=paper["title"],
            abstract=paper["abstract"],
            related_work_text=rw_text,
            gold_citation_titles=gold_titles,
            num_gold_citations=len(gold_titles),
            related_work_section_name=rw_name,
        ))

        time.sleep(0.3)  # rate limit

    logger.info(f"成功提取 {len(records)} 篇 ICML 论文")
    logger.info(f"跳过统计: {json.dumps(skipped, indent=2)}")
    return records


def main():
    parser = argparse.ArgumentParser(description="ICML 2026 数据采集")
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument(
        "--output", type=str,
        default=str(config.DATA_DIR / "icml2026" / "benchmark.jsonl"),
    )
    args = parser.parse_args()

    records = build_icml_benchmark(max_papers=args.max_papers)
    save_benchmark(records, Path(args.output))

    if records:
        cite_counts = [r.num_gold_citations for r in records]
        print(f"\n=== ICML 2026 数据集统计 ===")
        print(f"论文总数: {len(records)}")
        print(f"Gold citations 均值: {sum(cite_counts)/len(cite_counts):.1f}")
        print(f"Gold citations 范围: [{min(cite_counts)}, {max(cite_counts)}]")


if __name__ == "__main__":
    main()
