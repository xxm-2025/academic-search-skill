"""为 PaSa paper title database 构建 BM25 索引。

PaSa 发布的 `paper_database/id2paper.json` 是 `arxiv_id -> title` 映射，规模约
56.9 万篇。这个脚本把标题文本 token 化后构建 BM25 索引，保存到
`eval/pasa/data/title_bm25_index.pkl`，供 `run_eval.py` 做静态、可复现的本地检索。
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

import config


def tokenize(text: str) -> list[str]:
    """把标题转换为 BM25 token。

    参数:
        text: 原始标题文本。
    返回值:
        小写英文/数字 token 列表。
    """

    return re.findall(r"[a-z0-9]+", text.lower())


def load_id2title(path: Path) -> dict[str, str]:
    """加载 PaSa `id2paper.json`。

    参数:
        path: `id2paper.json` 路径。
    返回值:
        arxiv_id 到 title 的映射。
    """

    with path.open("r", encoding="utf-8") as file:
        raw: dict[str, str] = json.load(file)
    return {str(arxiv_id): str(title) for arxiv_id, title in raw.items() if title}


def build_index(id2title: dict[str, str]) -> tuple[BM25Okapi, list[str], list[str]]:
    """构建 BM25 索引。

    参数:
        id2title: arxiv_id 到 title 的映射。
    返回值:
        `(bm25, arxiv_ids, titles)`，后两者与 BM25 corpus 下标对齐。
    """

    arxiv_ids: list[str] = []
    titles: list[str] = []
    corpus: list[list[str]] = []
    for arxiv_id, title in tqdm(id2title.items(), desc="处理 PaSa titles"):
        tokens = tokenize(title)
        if not tokens:
            continue
        arxiv_ids.append(arxiv_id)
        titles.append(title)
        corpus.append(tokens)
    return BM25Okapi(corpus), arxiv_ids, titles


def save_index(bm25: BM25Okapi, arxiv_ids: list[str], titles: list[str], path: Path) -> None:
    """保存 BM25 索引。

    参数:
        bm25: BM25Okapi 实例。
        arxiv_ids: 下标对齐的 arxiv_id 列表。
        titles: 下标对齐的 title 列表。
        path: 输出 pickle 路径。
    返回值:
        无。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump({"bm25": bm25, "arxiv_ids": arxiv_ids, "titles": titles}, file)


def main() -> None:
    """构建并保存 PaSa title BM25 索引。

    参数:
        无。
    返回值:
        无。
    """

    id2title = load_id2title(config.PAPER_DB_PATH)
    print(f"Loaded {len(id2title)} PaSa papers from {config.PAPER_DB_PATH}")
    bm25, arxiv_ids, titles = build_index(id2title)
    save_index(bm25, arxiv_ids, titles, config.BM25_PATH)
    print(f"Saved BM25 index to {config.BM25_PATH}")


if __name__ == "__main__":
    main()

