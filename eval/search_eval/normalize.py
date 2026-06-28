"""论文引用归一化与匹配工具。

本文件把系统输出和 gold answer 中的论文统一成稳定 key。匹配优先级为
arXiv ID > DOI > 归一化标题；这样可以避免同一篇论文因为 URL、大小写、
标点或版本号差异被误判为不同论文。
"""

from __future__ import annotations

import re
from typing import Optional

from search_eval.schema import PaperRef

ARXIV_PATTERN = re.compile(
    r"(?:(?:arxiv:)?\s*)?(\d{4}\.\d{4,5})(?:v\d+)?",
    flags=re.IGNORECASE,
)
DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", flags=re.IGNORECASE)
SPACE_PATTERN = re.compile(r"\s+")
PUNCT_PATTERN = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")


def normalize_arxiv_id(value: Optional[str]) -> Optional[str]:
    """归一化 arXiv ID。

    参数:
        value: 原始 arXiv ID、arXiv URL 或包含 arXiv ID 的字符串。
    返回值:
        去掉版本号后的 arXiv ID；无法识别则为 None。
    """

    if not value:
        return None
    match = ARXIV_PATTERN.search(value)
    return match.group(1).lower() if match else None


def extract_arxiv_id_from_url(url: Optional[str]) -> Optional[str]:
    """从 URL 中提取 arXiv ID。

    参数:
        url: 论文 URL。
    返回值:
        arXiv ID；无法识别则为 None。
    """

    return normalize_arxiv_id(url)


def normalize_doi(value: Optional[str]) -> Optional[str]:
    """归一化 DOI。

    参数:
        value: 原始 DOI 或 DOI URL。
    返回值:
        小写 DOI；无法识别则为 None。
    """

    if not value:
        return None
    match = DOI_PATTERN.search(value)
    if not match:
        return None
    return match.group(1).rstrip(".").lower()


def normalize_title(title: Optional[str]) -> Optional[str]:
    """归一化论文标题。

    参数:
        title: 原始论文标题。
    返回值:
        小写、压缩空白、弱化标点后的标题 key；空标题返回 None。
    """

    if not title:
        return None
    lowered = title.lower().strip()
    without_punct = PUNCT_PATTERN.sub(" ", lowered)
    normalized = SPACE_PATTERN.sub(" ", without_punct).strip()
    return normalized or None


def paper_key(paper: PaperRef) -> Optional[str]:
    """生成论文匹配 key。

    参数:
        paper: 论文引用信息。
    返回值:
        稳定匹配 key；信息不足时为 None。
    """

    arxiv_id = normalize_arxiv_id(paper.arxiv_id) or extract_arxiv_id_from_url(paper.url)
    if arxiv_id:
        return f"arxiv:{arxiv_id}"

    doi = normalize_doi(paper.doi) or normalize_doi(paper.url)
    if doi:
        return f"doi:{doi}"

    title = normalize_title(paper.title)
    if title:
        return f"title:{title}"
    return None


def paper_keys(paper: PaperRef) -> set[str]:
    """生成论文所有可用匹配 key。

    参数:
        paper: 论文引用信息。
    返回值:
        包含 arXiv、DOI、标题等所有可用 key 的集合。
    """

    keys: set[str] = set()
    arxiv_id = normalize_arxiv_id(paper.arxiv_id) or extract_arxiv_id_from_url(paper.url)
    if arxiv_id:
        keys.add(f"arxiv:{arxiv_id}")

    doi = normalize_doi(paper.doi) or normalize_doi(paper.url)
    if doi:
        keys.add(f"doi:{doi}")

    title = normalize_title(paper.title)
    if title:
        keys.add(f"title:{title}")
    return keys


def is_valid_paper_ref(paper: PaperRef) -> bool:
    """判断候选论文是否有最基本的可验证信息。

    参数:
        paper: 论文引用信息。
    返回值:
        title、arXiv ID、DOI、URL 至少一个可用时返回 True。
    """

    return any([normalize_title(paper.title), normalize_arxiv_id(paper.arxiv_id), normalize_doi(paper.doi), paper.url])
