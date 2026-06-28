"""把 PASA / LitSearch / Sage 等原始数据转成统一 eval cases JSONL。

脚本采用宽松字段识别：只要原始样本里能找到 query/question 和
gold/answer/relevant papers，就会转换成统一 schema。对于 PASA
AutoScholarQuery，可额外开启 hard subset 抽样，优先选择答案数多、query
更长、query 与 gold 标题重合更低的复杂搜索样本。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

from search_eval.jsonl import write_jsonl
from search_eval.normalize import normalize_title
from search_eval.schema import EvaluationCase, PaperRef

ARXIV_PATTERN = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?", flags=re.IGNORECASE)
WORD_PATTERN = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含输入目录、输出路径、数据源和抽样参数。
    """

    parser = argparse.ArgumentParser(description="准备统一搜索评估数据集")
    parser.add_argument("--input", required=True, type=Path, help="原始数据目录或 JSON/JSONL 文件")
    parser.add_argument("--output", required=True, type=Path, help="输出 eval cases JSONL")
    parser.add_argument("--source", required=True, help="数据源名，例如 pasa_real、pasa_auto、sage")
    parser.add_argument("--limit", type=int, default=None, help="最多输出多少条")
    parser.add_argument("--hard", action="store_true", help="按 difficulty score 选择 hard subset")
    return parser.parse_args()


def read_raw_records(input_path: Path) -> list[dict[str, Any]]:
    """读取原始 JSON/JSONL 记录。

    参数:
        input_path: 数据目录或单个文件。
    返回值:
        原始 JSON object 列表。
    """

    files = [input_path] if input_path.is_file() else sorted(input_path.rglob("*"))
    records: list[dict[str, Any]] = []
    table_files: list[Path] = []
    for file_path in files:
        if file_path.suffix.lower() == ".jsonl":
            records.extend(read_jsonl_records(file_path))
        elif file_path.suffix.lower() == ".json":
            records.extend(read_json_records(file_path))
        elif file_path.suffix.lower() in [".parquet", ".csv"]:
            table_files.append(file_path)
    if table_files:
        records.extend(read_table_records(table_files))
    return records


def read_table_records(paths: list[Path]) -> list[dict[str, Any]]:
    """读取 parquet/csv 原始记录。

    参数:
        paths: parquet 或 csv 文件路径列表。
    返回值:
        JSON object 列表。
    """

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("读取 parquet/csv 需要先安装 datasets：pip install -U datasets") from error

    records: list[dict[str, Any]] = []
    by_suffix: dict[str, list[str]] = {}
    for path in paths:
        by_suffix.setdefault(path.suffix.lower(), []).append(str(path))

    for suffix, file_paths in by_suffix.items():
        loader_name = "parquet" if suffix == ".parquet" else "csv"
        dataset_dict = load_dataset(loader_name, data_files=file_paths)
        for split in dataset_dict:
            for row in dataset_dict[split]:
                if isinstance(row, dict):
                    records.append(row)
    return records


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 原始记录。

    参数:
        path: JSONL 文件路径。
    返回值:
        JSON object 列表。
    """

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def read_json_records(path: Path) -> list[dict[str, Any]]:
    """读取 JSON 原始记录。

    参数:
        path: JSON 文件路径。
    返回值:
        JSON object 列表。
    """

    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    return flatten_json_records(value)


def flatten_json_records(value: Any) -> list[dict[str, Any]]:
    """从嵌套 JSON 中抽取候选样本对象。

    参数:
        value: 任意 JSON 值。
    返回值:
        可能包含 query 和 answer 字段的对象列表。
    """

    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ["data", "records", "examples", "queries", "questions", "train", "dev", "test"]:
            nested = value.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
        if find_query(value) and find_gold_papers(value):
            return [value]
    return []


def find_query(record: dict[str, Any]) -> Optional[str]:
    """从原始记录中寻找 query 文本。

    参数:
        record: 原始样本对象。
    返回值:
        query 字符串；找不到则为 None。
    """

    for key in ["query", "question", "prompt", "instruction", "user_query"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def find_gold_papers(record: dict[str, Any]) -> list[PaperRef]:
    """从原始记录中寻找 gold papers。

    参数:
        record: 原始样本对象。
    返回值:
        PaperRef 列表。
    """

    for key in [
        "gold_papers",
        "answer_papers",
        "answers",
        "answer",
        "relevant_papers",
        "positive_papers",
        "papers",
        "targets",
        "cited_paper",
    ]:
        value = record.get(key)
        papers = parse_paper_list(value)
        if papers:
            return papers
    sage_papers = parse_sage_ground_truth(record.get("ground_truth"))
    if sage_papers:
        return sage_papers
    autoresearch_papers = parse_parallel_answer_fields(record)
    if autoresearch_papers:
        return autoresearch_papers
    return []


def parse_sage_ground_truth(value: Any) -> list[PaperRef]:
    """解析 Sage open-ended 的分层 ground_truth。

    参数:
        value: Sage ground_truth 字段。
    返回值:
        PaperRef 列表。
    """

    if not isinstance(value, dict):
        return []
    papers: list[PaperRef] = []
    for key in ["most_relevant", "relevant"]:
        papers.extend(parse_paper_list(value.get(key)))
    return papers


def parse_parallel_answer_fields(record: dict[str, Any]) -> list[PaperRef]:
    """解析 AutoResearchBench 的 answer/arxiv_id 并列字段。

    参数:
        record: 原始样本对象。
    返回值:
        PaperRef 列表。
    """

    answers = record.get("answer")
    arxiv_ids = record.get("arxiv_id")
    if not isinstance(answers, list):
        return []
    papers: list[PaperRef] = []
    for index, answer in enumerate(answers):
        if not isinstance(answer, str):
            continue
        arxiv_id = arxiv_ids[index] if isinstance(arxiv_ids, list) and index < len(arxiv_ids) else None
        papers.append(PaperRef(title=answer, arxiv_id=arxiv_id if isinstance(arxiv_id, str) else None))
    return papers


def parse_paper_list(value: Any) -> list[PaperRef]:
    """解析各种形式的论文列表。

    参数:
        value: 原始论文列表，可能是 object、string 或 list。
    返回值:
        PaperRef 列表。
    """

    if not isinstance(value, list):
        return []
    papers: list[PaperRef] = []
    for item in value:
        paper = parse_paper(item)
        if paper is not None:
            papers.append(paper)
    return papers


def parse_paper(value: Any) -> Optional[PaperRef]:
    """解析单篇论文。

    参数:
        value: 原始论文表示，支持 dict 或 string。
    返回值:
        PaperRef；无法解析则为 None。
    """

    if isinstance(value, str):
        arxiv_match = ARXIV_PATTERN.search(value)
        return PaperRef(title=value.strip(), arxiv_id=arxiv_match.group(1) if arxiv_match else None)
    if not isinstance(value, dict):
        return None

    title = first_str(value, ["title", "paper_title", "name"])
    arxiv_id = first_str(value, ["arxiv_id", "arxiv", "arxivId"])
    doi = first_str(value, ["doi", "DOI"])
    url = first_str(value, ["url", "paper_url", "source_url"])
    authors = first_str(value, ["authors", "author"])
    year = first_int(value, ["year", "publication_year"])
    if not any([title, arxiv_id, doi, url]):
        return None
    return PaperRef(title=title or "", authors=authors, year=year, url=url, arxiv_id=arxiv_id, doi=doi)


def first_str(record: dict[str, Any], keys: list[str]) -> Optional[str]:
    """返回第一个非空字符串字段。

    参数:
        record: 原始对象。
        keys: 候选字段名。
    返回值:
        字符串或 None。
    """

    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def first_int(record: dict[str, Any], keys: list[str]) -> Optional[int]:
    """返回第一个可解析为整数的字段。

    参数:
        record: 原始对象。
        keys: 候选字段名。
    返回值:
        整数或 None。
    """

    for key in keys:
        value = record.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def build_case(record: dict[str, Any], source: str, index: int) -> Optional[EvaluationCase]:
    """把原始记录转换为 EvaluationCase。

    参数:
        record: 原始样本对象。
        source: 数据源名。
        index: 当前记录序号。
    返回值:
        EvaluationCase；字段不足则为 None。
    """

    query = find_query(record)
    gold_papers = find_gold_papers(record)
    if not query or not gold_papers:
        return None

    original_id = first_str(record, ["id", "case_id", "query_id", "qid"])
    case_id = original_id or f"{source}_{index:05d}"
    query_date = first_str(record, ["query_date", "date"])
    difficulty = difficulty_score(query, gold_papers)
    return EvaluationCase(
        case_id=case_id,
        source=source,
        query=query,
        gold_papers=gold_papers,
        query_date=query_date,
        metadata={"difficulty": difficulty, "gold_count": len(gold_papers)},
    )


def difficulty_score(query: str, gold_papers: list[PaperRef]) -> float:
    """估算搜索样本难度。

    参数:
        query: 搜索 query。
        gold_papers: gold 论文列表。
    返回值:
        0 到 1 附近的难度分，越高越适合作 hard subset。
    """

    answer_count_score = min(len(gold_papers) / 10.0, 1.0)
    query_length_score = min(len(query.split()) / 60.0, 1.0)
    overlap_score = 1.0 - title_overlap(query, gold_papers)
    return 0.45 * answer_count_score + 0.25 * query_length_score + 0.30 * overlap_score


def title_overlap(query: str, gold_papers: list[PaperRef]) -> float:
    """计算 query 与 gold 标题词面的最大重合度。

    参数:
        query: 搜索 query。
        gold_papers: gold 论文列表。
    返回值:
        0 到 1 的最大词重合比例。
    """

    query_tokens = set(WORD_PATTERN.findall(normalize_title(query) or ""))
    if not query_tokens:
        return 0.0
    overlaps: list[float] = []
    for paper in gold_papers:
        title_tokens = set(WORD_PATTERN.findall(normalize_title(paper.title) or ""))
        if title_tokens:
            overlaps.append(len(query_tokens & title_tokens) / len(query_tokens | title_tokens))
    return max(overlaps) if overlaps else 0.0


def main() -> None:
    """执行数据集转换。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    records = read_raw_records(args.input)
    cases = [
        case
        for index, record in enumerate(records, start=1)
        if (case := build_case(record, source=args.source, index=index)) is not None
    ]

    if args.hard:
        cases.sort(key=lambda item: float(item.metadata["difficulty"]), reverse=True)
    if args.limit is not None:
        cases = cases[: args.limit]

    write_jsonl(args.output, cases)
    print(f"wrote {len(cases)} cases to {args.output}")


if __name__ == "__main__":
    main()
