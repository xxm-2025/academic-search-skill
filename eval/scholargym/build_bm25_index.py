"""构建 BM25 索引。

基于 ScholarGym 570K paper corpus 构建 BM25 倒排索引，用于静态检索。
"""

import json
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Any

from rank_bm25 import BM25Okapi
from tqdm import tqdm

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_paper_db(path: str) -> Dict[str, Dict[str, Any]]:
    """加载论文数据库。

    参数:
        path: JSON 文件路径
    返回:
        arxiv_id -> paper 字典
    """
    logger.info(f"加载论文数据库: {path}")
    with open(path, "r", encoding="utf-8") as f:
        papers = json.load(f)
    logger.info(f"共加载 {len(papers)} 篇论文")
    return papers


def tokenize(text: str) -> List[str]:
    """简单分词：小写 + 空格分割。

    参数:
        text: 输入文本
    返回:
        token 列表
    """
    return text.lower().split()


def build_bm25_index(papers: Dict[str, Dict[str, Any]]) -> tuple:
    """构建 BM25 索引。

    参数:
        papers: arxiv_id -> paper 字典
    返回:
        (BM25Okapi 索引, arxiv_id 列表)
    """
    logger.info("构建 BM25 索引...")
    
    arxiv_ids = []
    corpus = []
    
    for arxiv_id, paper in tqdm(papers.items(), desc="处理论文"):
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        text = f"{title} {abstract}"
        tokens = tokenize(text)
        
        arxiv_ids.append(arxiv_id)
        corpus.append(tokens)
    
    logger.info(f"构建 BM25 索引 ({len(corpus)} 文档)...")
    bm25 = BM25Okapi(corpus)
    
    return bm25, arxiv_ids


def save_index(bm25: BM25Okapi, arxiv_ids: List[str], output_path: str) -> None:
    """保存索引到文件。

    参数:
        bm25: BM25 索引
        arxiv_ids: arxiv_id 列表
        output_path: 输出路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "wb") as f:
        pickle.dump({"bm25": bm25, "arxiv_ids": arxiv_ids}, f)
    
    logger.info(f"索引已保存: {output_path}")


def main():
    """主函数：构建并保存 BM25 索引。"""
    papers = load_paper_db(config.PAPER_DB_PATH)
    bm25, arxiv_ids = build_bm25_index(papers)
    save_index(bm25, arxiv_ids, config.BM25_PATH)
    logger.info("完成！")


if __name__ == "__main__":
    main()
