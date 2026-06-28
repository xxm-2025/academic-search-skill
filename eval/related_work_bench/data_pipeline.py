"""Related Work Benchmark 数据管线。

从 HuggingFace 加载 ICLR 2026 / ICML 2026 论文元数据，下载 PDF，
用 PyMuPDF 提取全文后解析 sections，最终提取：
- title, abstract
- related work 段落原文
- gold citation 标题列表（从 related work 中的引用标记映射到 references 段）

输出一份 JSONL 格式的 benchmark 数据集。

运行方式:
    python data_pipeline.py --max-papers 100 [--output data/iclr2026/benchmark.jsonl]
"""

import argparse
import json
import logging
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from tqdm import tqdm

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class PaperRecord:
    """一篇论文的 benchmark 数据记录。"""
    paper_id: str
    venue: str
    title: str
    abstract: str
    related_work_text: str
    gold_citation_titles: list[str] = field(default_factory=list)
    num_gold_citations: int = 0
    related_work_section_name: str = ""


# =============================================================================
# PDF 下载 + 文本提取
# =============================================================================

def download_pdf(url: str, save_path: Path) -> bool:
    """下载 PDF 文件。

    参数:
        url: PDF 下载链接
        save_path: 本地保存路径

    返回:
        是否下载成功
    """
    if save_path.exists() and save_path.stat().st_size > 1000:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            save_path.write_bytes(resp.read())
        return True
    except Exception as e:
        logger.debug(f"PDF 下载失败 {url}: {e}")
        return False


def extract_text_from_pdf(pdf_path: Path) -> str:
    """用 PyMuPDF 从 PDF 提取全文。

    参数:
        pdf_path: PDF 文件路径

    返回:
        提取的纯文本
    """
    doc = fitz.open(str(pdf_path))
    pages: list[str] = []
    for page in doc:
        pages.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages)


# =============================================================================
# Section 切分
# =============================================================================

# 匹配常见 section 标题：数字编号或直接标题
_SECTION_HEADER_RE = re.compile(
    r"^(?:"
    r"(\d+(?:\.\d+)*)\s*\.?\s+"  # "2 Related Work" or "2. Related Work"
    r"|"
    r"(?=[A-Z])"  # 首字母大写开头的独立行
    r")"
    r"([A-Z][^\n]{2,80})"  # 标题文本
    r"\s*$",
    re.MULTILINE,
)

_RW_NAMES = {
    "related work", "related works", "related literature",
    "prior work", "background and related work",
    "related work and background", "literature review",
    "background and related works", "related work and preliminaries",
}

_REF_NAMES = {"references", "bibliography", "reference"}


def split_into_sections(text: str) -> dict[str, str]:
    """将论文全文切分为 section name -> content 的映射。

    使用启发式方法识别 section headers（独立行，短文本，可能有编号）。

    参数:
        text: PDF 提取的全文

    返回:
        {section_name: content} 字典
    """
    lines = text.split("\n")
    sections: dict[str, str] = {}
    current_section = "_preamble"
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            current_lines.append("")
            continue

        is_header = _is_section_header(stripped)
        if is_header:
            if current_lines:
                sections[current_section] = "\n".join(current_lines).strip()
            current_section = _normalize_section_name(stripped)
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections[current_section] = "\n".join(current_lines).strip()

    return sections


def _is_section_header(line: str) -> bool:
    """判断一行是否是 section header。"""
    if len(line) > 100 or len(line) < 3:
        return False

    # 数字编号 + 标题: "2 Related Work", "3. Method", "A.1 Details"
    if re.match(r"^[A-Z]?\d+(?:\.\d+)*\.?\s+[A-Z]", line):
        return True

    # 全大写标题: "RELATED WORK", "REFERENCES"
    if line.isupper() and len(line.split()) <= 6:
        return True

    # 短标题，首字母大写，不以标点/小写结尾
    if (len(line) < 60 and
        line[0].isupper() and
        not line.endswith((",", ".", ";", ":", ")")) and
        line.lower() in _RW_NAMES | _REF_NAMES | {
            "introduction", "method", "methods", "methodology",
            "experiments", "experiment", "results", "conclusion",
            "conclusions", "discussion", "abstract", "appendix",
            "acknowledgments", "acknowledgements", "limitations",
            "ethical considerations", "broader impact",
            "preliminary", "preliminaries", "background",
            "analysis", "evaluation", "setup", "ablation study",
        }):
        return True

    return False


def _normalize_section_name(line: str) -> str:
    """标准化 section 名称（去编号、统一大小写）。"""
    # 去掉编号前缀
    cleaned = re.sub(r"^[A-Z]?\d+(?:\.\d+)*\.?\s+", "", line.strip())
    return cleaned.strip()


# =============================================================================
# Related Work / References 定位
# =============================================================================

def find_related_work_section(sections: dict[str, str]) -> Optional[tuple[str, str]]:
    """从 sections 中找到 Related Work 段落。

    参数:
        sections: section_name -> content 的映射

    返回:
        (section_name, content) 或 None
    """
    normalized = {k.strip().lower(): (k, v) for k, v in sections.items()}
    for target in _RW_NAMES:
        if target in normalized:
            name, content = normalized[target]
            if content and len(content.strip()) > 100:
                return name, content

    for key, (name, content) in normalized.items():
        if "related work" in key and content and len(content.strip()) > 100:
            return name, content
    return None


def find_references_section(sections: dict[str, str]) -> Optional[str]:
    """从 sections 中找到 References 段落。

    参数:
        sections: section_name -> content 的映射

    返回:
        references 段原文，或 None
    """
    normalized = {k.strip().lower(): v for k, v in sections.items()}
    for target in _REF_NAMES:
        if target in normalized and normalized[target] and len(normalized[target]) > 50:
            return normalized[target]
    return None


# =============================================================================
# References 段解析：提取编号 -> 标题映射
# =============================================================================

def _clean_text(text: str) -> str:
    """去除多余空白、合并换行。"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_numbered_references(ref_text: str) -> dict[int, str]:
    """解析编号式引用列表，提取 编号 -> 标题 的映射。

    支持格式:
        [1] Author1, Author2. Title of the paper. Venue, 2025.
        [1]. Author1, Author2. Title. Venue, 2025.
        1. Author1 et al. Title here. In Proc...
        1) Author1 et al. Title here.

    参数:
        ref_text: references 段原文

    返回:
        {编号: 标题} 的字典
    """
    ref_text = _clean_text(ref_text)

    # 用 finditer 定位所有编号标记（比 split 更灵活，支持 [N] 格式）
    markers: list[tuple[int, int, int]] = []  # (ref_number, marker_start, text_start)

    # 格式1: [N] 或 [N].
    for m in re.finditer(r"\[(\d{1,3})\]\.?\s+", ref_text):
        markers.append((int(m.group(1)), m.start(), m.end()))

    # 格式2: N. 或 N)（仅当格式1 未找到时，避免把年份误识别为编号）
    if not markers:
        for m in re.finditer(r"(?:^|\s)(\d{1,3})[\.\)]\s+", ref_text):
            num = int(m.group(1))
            if num < 200:
                markers.append((num, m.start(), m.end()))

    if not markers:
        return {}

    markers.sort(key=lambda x: x[1])

    result: dict[int, str] = {}
    for i, (idx, _, text_start) in enumerate(markers):
        text_end = markers[i + 1][1] if i + 1 < len(markers) else len(ref_text)
        content = ref_text[text_start:text_end].strip()
        title = _extract_title_from_ref_entry(content)
        if title:
            result[idx] = title
    return result


def _split_reference_entries(ref_text: str) -> list[str]:
    """将 references 段切分为独立条目（支持空行分隔和连续排列两种格式）。

    ICML/NeurIPS 等会议的 PDF 通常无空行分隔，条目连续排列，
    每条以 "Surname, I." 开头。本函数同时支持两种格式。

    参数:
        ref_text: references 段原文

    返回:
        条目字符串列表
    """
    # 策略1：空行分隔（ICLR 等部分会议格式）
    paragraphs = re.split(r"\n\s*\n", ref_text)
    clean_paras = [_clean_text(p) for p in paragraphs if len(p.strip()) > 30]
    if len(clean_paras) >= 5:
        return clean_paras

    # 策略2：连续文本，按条目边界模式切分
    text = _clean_text(ref_text)

    starts: list[int] = [0]

    # 模式A: "year. Surname, I." (ICML/NeurIPS 带缩写名格式)
    for m in re.finditer(r"\.\s+([A-Z][a-z]{1,25},\s+[A-Z]\.)", text):
        pos = m.start(1)
        before = text[max(0, pos - 12):pos].strip()
        if re.search(r"\band\s*$", before, re.IGNORECASE):
            continue
        starts.append(pos)

    # 模式B: "year. Firstname Lastname" (ICLR 全名格式)
    for m in re.finditer(r"(\d{4}[a-z]?)\.\s+([A-Z][a-z]+\s+[A-Z])", text):
        pos = m.start(2)
        before = text[max(0, pos - 12):pos].strip()
        if re.search(r"\band\s*$", before, re.IGNORECASE):
            continue
        starts.append(pos)

    # 模式C: "[N]" 编号标记（NeurIPS 等）
    for m in re.finditer(r"\[(\d{1,3})\]\.?\s+", text):
        starts.append(m.start())

    starts = sorted(set(starts))
    entries: list[str] = []
    for i in range(len(starts)):
        s = starts[i]
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        entry = text[s:e].strip()
        if len(entry) > 30:
            entries.append(entry)

    # 策略3 fallback：按行首 "Surname, I." 切分
    if len(entries) < 3:
        entries = _split_by_line_start(ref_text)

    return entries


def _split_by_line_start(ref_text: str) -> list[str]:
    """按行首作者名模式切分 reference 条目（fallback）。

    同时支持:
      - "Surname, I." (ICML/NeurIPS)
      - "Firstname Lastname" (ICLR)
      - "[N] Author" (NeurIPS numbered)
    """
    lines = ref_text.split("\n")
    entries: list[str] = []
    current: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                entries.append(" ".join(current))
                current = []
            continue

        # 判断是否是新条目的开头
        is_new = False
        if current:
            prev_text = " ".join(current[-2:]) if len(current) >= 2 else current[-1]
            prev_ends_entry = bool(re.search(r"(?:\d{4}[a-z]?|\.pdf|\.html)\.\s*$", prev_text))

            # [N] 编号开头
            if re.match(r"^\[\d{1,3}\]", stripped):
                is_new = True
            # "Surname, I." 开头 + 前文结尾像条目结束
            elif (re.match(r"^[A-Z][a-z]+,\s+[A-Z]\.", stripped)
                  and prev_ends_entry
                  and not re.search(r"\band\s*$", current[-1])):
                is_new = True
            # "Firstname Lastname" 开头 + 前文以年份.结尾
            elif (re.match(r"^[A-Z][a-z]+\s+[A-Z]", stripped)
                  and prev_ends_entry
                  and len(current) >= 2):
                is_new = True

        if is_new:
            entries.append(" ".join(current))
            current = []

        current.append(stripped)

    if current:
        entries.append(" ".join(current))
    return [e for e in entries if len(e) > 30]


def _extract_title_from_bib_entry(entry: str) -> Optional[str]:
    """从一条 bibliography 条目中提取标题。

    支持多种会议格式：
        ICML: "Author1, I., Author2, I., and Author3, I. Title here. In Venue, Year."
        ICLR: "Firstname Lastname, Firstname Lastname, and Firstname Lastname. Title. Venue, Year."
        ICLR: "Firstname Lastname. Title. arXiv:XXXX, Year."
        NeurIPS: "[N] I. Surname, I. Surname, ..., and I. Surname. Title. Venue, Year."

    参数:
        entry: 单条 reference 文本（已 clean）

    返回:
        提取的标题，或 None
    """
    # 去掉开头的编号标记 [N]
    cleaned = re.sub(r"^\[\d{1,3}\]\.?\s*", "", entry).strip()
    if not cleaned:
        return None

    # Case 1: 含 "and" 的多作者
    # 1a: "and Surname, I." (ICML 缩写格式)
    m = re.search(r"\band\s+[\w][\w\s.,-]*,\s+(?:[A-Z]\.\s*)+", cleaned)
    if m:
        after = cleaned[m.end():].strip()
        if after and after[0].isupper():
            return _extract_title_sentence(after)

    # 1b: "and Firstname Lastname." 或 "and Firstname MiddleName Lastname."（ICLR 全名格式）
    m = re.search(r"\band\s+[A-Z][a-z]+(?:\s+[A-Z][\w-]*)+\.\s+([A-Z])", cleaned)
    if m:
        return _extract_title_sentence(cleaned[m.start(1):])

    # 1c: "et al." 后的标题（NeurIPS "I. Surname et al." 格式）
    m = re.search(r"\bet\s+al\.?\s*[.,]?\s+([A-Z])", cleaned)
    if m:
        return _extract_title_sentence(cleaned[m.start(1):])

    # Case 2: 单/双作者（ICML 缩写格式）
    # 找 "Initial. TitleWord" 过渡点
    for m2 in re.finditer(r"[A-Z]\.\s+([A-Z]\w{2,})", cleaned):
        candidate_pos = m2.start(1)
        after_30 = cleaned[candidate_pos:candidate_pos + 40]
        # 排除后面紧跟 "Surname, I." 的（仍在作者列表中）
        if re.match(r"^[A-Z][a-z]+,\s+[A-Z]\.", after_30):
            continue
        # 排除后面紧跟 "Surname," 的全名格式续写
        if re.match(r"^[A-Z][a-z]+\s+[A-Z][a-z]+,", after_30):
            continue
        if "," in cleaned[:m2.start()] or len(cleaned[:m2.start()].split()) <= 4:
            return _extract_title_sentence(cleaned[candidate_pos:])

    # Case 3: 单作者全名 "Firstname Lastname. Title."（无逗号、短作者块）
    for m3 in re.finditer(r"\.\s+([A-Z]\w{2,})", cleaned):
        before = cleaned[:m3.start()]
        # 作者块应该比较短（< 50 字符）且不含逗号（单作者）
        if len(before) < 50 and "," not in before:
            return _extract_title_sentence(cleaned[m3.start(1):])
        # 或者前面有逗号（多作者全名），检查前文是否全是人名
        if len(before) < 120 and re.match(r"^[A-Z][\w\s,.-]+$", before):
            candidate = cleaned[m3.start(1):]
            # 确认这不是另一个作者名（后面不紧跟逗号+名字）
            if not re.match(r"^[A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?,", candidate):
                return _extract_title_sentence(candidate)

    return None


def _extract_title_sentence(text: str) -> Optional[str]:
    """从标题起始位置提取标题文本（到 venue/meta 标记处截止）。

    参数:
        text: 从标题开头到条目结尾的文本

    返回:
        标题字符串，或 None
    """
    # 标题结束标志：venue / publisher / arXiv / URL 等
    venue_m = re.search(
        r"\.\s+(?:[Ii]n\s+[A-Z]|arXiv|Proceedings|Technical|"
        r"Preprint|URL\s|http|doi:|pp\.\s|vol\.\s|Chapter\s)",
        text,
    )
    if venue_m and venue_m.start() > 5:
        return _normalize_title(text[:venue_m.start()])

    # 查找非缩写句号（排除 "et al.", "pp." 等）
    _ABBREVS = re.compile(r"\b(?:al|pp|vol|vs|etc|Dr|Mr|Jr|Sr|St|ed|no|Proc|Trans|Conf)\s*$", re.I)
    for m in re.finditer(r"\.(?:\s|$)", text):
        pos = m.start()
        if pos < 10:
            continue
        if _ABBREVS.search(text[max(0, pos - 6):pos]):
            continue
        after = text[pos + 1:pos + 3].strip()
        if after and after[0].islower():
            continue
        return _normalize_title(text[:pos])

    # fallback: 到年份/逗号截止
    year_m = re.search(r",\s*\d{4}[a-z]?\.", text)
    if year_m and year_m.start() > 15:
        return _normalize_title(text[:year_m.start()])

    return _normalize_title(text.rstrip(". ,")) if len(text) > 15 else None


def _find_title_for_citation(
    entries: list[str],
    surname: str,
    year: str,
) -> Optional[str]:
    """在 reference 条目列表中查找匹配 surname+year 的条目并提取标题。

    参数:
        entries: reference 条目列表
        surname: 第一作者姓氏
        year: 发表年份（含可选后缀如 '2024a'）

    返回:
        论文标题，或 None
    """
    surname_lower = surname.lower()
    year_base = year.rstrip("abcdefgh")

    for entry in entries:
        entry_lower = entry.lower()
        # 姓氏须出现在条目前半部分（作者区域）
        spos = entry_lower.find(surname_lower)
        if spos < 0 or spos > len(entry) // 2:
            continue
        if year_base not in entry:
            continue

        title = _extract_title_from_bib_entry(entry)
        if title and len(title) > 10:
            return title

    return None


def parse_author_year_references(ref_text: str) -> dict[str, str]:
    """解析作者-年份式引用列表，提取 key -> 标题。

    先将 references 切分为条目，再对每条提取第一作者姓氏+年份作为 key，
    同时提取标题。

    参数:
        ref_text: references 段原文（可能含 PDF 换行）

    返回:
        {"Surname_Year": title} 的字典
    """
    entries = _split_reference_entries(ref_text)
    result: dict[str, str] = {}

    for entry in entries:
        entry = _clean_text(entry)
        if len(entry) < 30:
            continue

        # 提取第一作者姓氏
        first_word = entry.split(",")[0].strip()
        words = first_word.split()
        if not words:
            continue
        surname = words[-1].rstrip(".")
        if len(surname) < 2 or not surname[0].isupper():
            continue

        # 提取年份
        year_match = re.search(r"\b((?:19|20)\d{2}[a-z]?)\b", entry)
        if not year_match:
            continue

        title = _extract_title_from_bib_entry(entry)
        if title and len(title) > 10:
            key = f"{surname}_{year_match.group(1)}"
            result[key] = title

    return result


def _extract_title_from_ref_entry(text: str) -> Optional[str]:
    """从单条 reference 条目中抽取论文标题。

    参数:
        text: reference 条目的正文部分

    返回:
        提取的标题，或 None
    """
    text = text.strip()
    if not text:
        return None

    quoted = re.search(r'["\u201c](.+?)["\u201d]', text)
    if quoted and len(quoted.group(1)) > 10:
        return _normalize_title(quoted.group(1))

    italic = re.search(r"[*_](.+?)[*_]", text)
    if italic and len(italic.group(1)) > 10:
        return _normalize_title(italic.group(1))

    # fallback: 按句号分割，找标题段
    sentences = re.split(r"\.(?:\s+[A-Z]|\s*$)", text, maxsplit=2)
    if sentences:
        candidate = sentences[0].strip().lstrip(". ")
        if len(candidate) > 15:
            return _normalize_title(candidate)
        elif len(sentences) > 1 and len(sentences[1].strip()) > 15:
            return _normalize_title(sentences[1].strip())

    return None


def _normalize_title(title: str) -> str:
    """标题归一化：去断字连字符、多余空白、首尾标点。"""
    # 修复 PDF 断字: "superposi- tion" -> "superposition"
    title = re.sub(r"(\w)- (\w)", r"\1\2", title)
    title = title.strip().strip(".,;:\"'")
    title = re.sub(r"\s+", " ", title)
    # 过滤明显不是标题的内容（太短或全是作者名片段）
    if len(title) < 10:
        return ""
    return title


# =============================================================================
# Citation Markers 抽取
# =============================================================================

def extract_numeric_citations(text: str) -> list[int]:
    """从文本中提取数字引用标记 [1], [2,3], [1-5] 等。

    参数:
        text: 含引用标记的文本

    返回:
        去重排序的引用编号列表
    """
    numbers: set[int] = set()
    bracket_pattern = r"\[(\d[\d,\s\-\u2013]*)\]"
    for match in re.finditer(bracket_pattern, text):
        inner = match.group(1)
        for part in re.split(r"[,\s]+", inner):
            part = part.strip()
            if not part:
                continue
            range_match = re.match(r"(\d+)\s*[-\u2013]\s*(\d+)", part)
            if range_match:
                lo, hi = int(range_match.group(1)), int(range_match.group(2))
                numbers.update(range(lo, hi + 1))
            elif part.isdigit():
                numbers.add(int(part))
    return sorted(numbers)


def extract_author_year_citations(text: str) -> list[str]:
    """从文本中提取作者-年份引用标记。

    支持: (Shao et al., 2023), (Wang and Li, 2024), Shao et al. (2023),
          (Shao et al., 2023; Wang et al., 2024a)

    参数:
        text: 含引用标记的文本

    返回:
        ["Surname_Year", ...] 格式的 key 列表
    """
    keys: set[str] = set()

    # 括号内引用: (Author et al., 2023; Other, 2024)
    paren_pattern = r"\(([^)]+?(?:19|20)\d{2}[a-z]?[^)]*)\)"
    for match in re.finditer(paren_pattern, text):
        inner = match.group(1)
        for part in re.split(r";", inner):
            _extract_single_author_year(part.strip(), keys)

    # 行内引用: Author et al. (2023), Author and Other (2024)
    inline_pattern = r"([A-Z][a-z]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][a-z]+))?)\s*\((\d{4}[a-z]?)\)"
    for match in re.finditer(inline_pattern, text):
        author_part = match.group(1).strip()
        year = match.group(2)
        surname = _get_first_surname(author_part)
        if surname:
            keys.add(f"{surname}_{year}")

    return sorted(keys)


def _extract_single_author_year(part: str, keys: set[str]) -> None:
    """从单个引用片段中提取 Surname_Year key。

    参数:
        part: 如 "Shao et al., 2023" 或 "Wang and Li, 2024a"
        keys: 输出集合
    """
    year_m = re.search(r"\b((?:19|20)\d{2}[a-z]?)\b", part)
    if not year_m:
        return
    author_part = part[:year_m.start()].strip().rstrip(",")
    surname = _get_first_surname(author_part)
    if surname:
        keys.add(f"{surname}_{year_m.group(1)}")


def _get_first_surname(author_str: str) -> str:
    """从作者字符串中提取第一作者姓氏。

    处理 "Shao et al.", "Wang and Li", "Shao" 等格式。

    参数:
        author_str: 作者字符串

    返回:
        第一作者姓氏，或空字符串
    """
    # 去掉 "et al." 后缀
    cleaned = re.sub(r"\s+et\s+al\.?\s*$", "", author_str.strip())
    # 去掉 "and ..." 后的部分
    cleaned = re.split(r"\s+and\s+", cleaned)[0].strip()
    # 取最后一个词（通常是姓氏）
    words = cleaned.split()
    if not words:
        return ""
    # 如果只有一个大写开头的词，直接用
    surname = words[-1].rstrip(",.")
    if len(surname) > 1 and surname[0].isupper():
        return surname
    return ""


# =============================================================================
# 完整的 gold citation 提取
# =============================================================================

def extract_gold_citations(rw_text: str, ref_text: str) -> list[str]:
    """从 Related Work 段和 References 段提取 gold citation 标题列表。

    对编号式引用 ([1], [2]) 使用编号→标题映射；
    对 author-year 引用 (Smith et al., 2023) 使用 surname+year 直接搜索
    匹配 reference 条目并提取标题。

    参数:
        rw_text: Related Work 段原文
        ref_text: References 段原文

    返回:
        gold citation 标题列表（已归一化、去重）
    """
    titles: list[str] = []

    # 1. 编号式引用
    numeric_cites = extract_numeric_citations(rw_text)
    if numeric_cites:
        num_refs = parse_numbered_references(ref_text)
        for idx in numeric_cites:
            if idx in num_refs:
                titles.append(num_refs[idx])

    # 2. Author-year 引用：直接搜索 reference 条目
    ay_cites = extract_author_year_citations(rw_text)
    if ay_cites:
        ref_entries = _split_reference_entries(ref_text)

        # 先用结构化 key 匹配
        ay_refs = parse_author_year_references(ref_text)
        matched_keys: set[str] = set()
        for key in ay_cites:
            if key in ay_refs:
                titles.append(ay_refs[key])
                matched_keys.add(key)

        # 未匹配的用 surname+year 直接搜索
        for key in ay_cites:
            if key in matched_keys:
                continue
            parts = key.rsplit("_", 1)
            if len(parts) != 2:
                continue
            surname, year = parts
            title = _find_title_for_citation(ref_entries, surname, year)
            if title:
                titles.append(title)

    seen: set[str] = set()
    deduped: list[str] = []
    for t in titles:
        norm = t.lower().strip()
        if norm not in seen and len(norm) > 5:
            seen.add(norm)
            deduped.append(t)

    return deduped


# =============================================================================
# HuggingFace ICLR 2026 数据加载
# =============================================================================

def load_iclr_papers(max_papers: int = 0) -> list[PaperRecord]:
    """从 HuggingFace 加载 ICLR 2026 论文元数据，下载 PDF 并解析。

    参数:
        max_papers: 最多处理的论文数，0 表示全量

    返回:
        PaperRecord 列表
    """
    from datasets import load_dataset

    logger.info("加载 HuggingFace 数据集 davidheineman/iclr-2026 ...")
    ds = load_dataset("davidheineman/iclr-2026", split="main")
    logger.info(f"数据集共 {len(ds)} 条记录")

    pdf_dir = config.DATA_DIR / "iclr2026" / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    records: list[PaperRecord] = []
    skipped = {
        "no_pdf_url": 0, "download_fail": 0, "parse_fail": 0,
        "no_rw": 0, "no_refs": 0, "few_cites": 0,
    }

    # 处理论文数的上限（多下载一些以应对过滤损耗）
    process_limit = max_papers * 5 if max_papers > 0 else len(ds)

    for i, row in enumerate(tqdm(ds, desc="处理 ICLR 2026 论文", total=min(process_limit, len(ds)))):
        if i >= process_limit:
            break
        if max_papers > 0 and len(records) >= max_papers:
            break

        title = (row.get("title") or "").strip()
        abstract = (row.get("abstract") or "").strip()
        forum_url = (row.get("url") or "").strip()
        paper_id = forum_url.split("id=")[-1] if "id=" in forum_url else f"iclr2026_{i:05d}"
        pdf_url = f"https://openreview.net/pdf?id={paper_id}" if paper_id else ""

        if not title or not abstract:
            skipped["no_pdf_url"] += 1
            continue
        if not pdf_url:
            skipped["no_pdf_url"] += 1
            continue

        pdf_path = pdf_dir / f"{paper_id}.pdf"
        if not download_pdf(pdf_url, pdf_path):
            skipped["download_fail"] += 1
            continue

        try:
            full_text = extract_text_from_pdf(pdf_path)
        except Exception as e:
            logger.debug(f"PDF 解析失败 {paper_id}: {e}")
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
            paper_id=str(paper_id),
            venue="ICLR 2026",
            title=title,
            abstract=abstract,
            related_work_text=rw_text,
            gold_citation_titles=gold_titles,
            num_gold_citations=len(gold_titles),
            related_work_section_name=rw_name,
        ))

    logger.info(f"成功提取 {len(records)} 篇论文")
    logger.info(f"跳过统计: {json.dumps(skipped, indent=2)}")
    return records


# =============================================================================
# 缓存
# =============================================================================

def save_benchmark(records: list[PaperRecord], output_path: Path) -> None:
    """将 PaperRecord 列表保存为 JSONL。

    参数:
        records: 论文记录列表
        output_path: 输出文件路径
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    logger.info(f"已保存 {len(records)} 条记录到 {output_path}")


def load_benchmark(input_path: Path) -> list[PaperRecord]:
    """从 JSONL 加载 PaperRecord 列表。

    参数:
        input_path: JSONL 文件路径

    返回:
        PaperRecord 列表
    """
    records: list[PaperRecord] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                records.append(PaperRecord(**data))
    logger.info(f"从 {input_path} 加载 {len(records)} 条记录")
    return records


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Related Work Benchmark 数据管线")
    parser.add_argument("--max-papers", type=int, default=0, help="最多处理论文数，0=全量")
    parser.add_argument(
        "--output", type=str,
        default=str(config.DATA_DIR / "iclr2026" / "benchmark.jsonl"),
    )
    args = parser.parse_args()

    records = load_iclr_papers(max_papers=args.max_papers)

    output_path = Path(args.output)
    save_benchmark(records, output_path)

    if records:
        cite_counts = [r.num_gold_citations for r in records]
        print(f"\n=== 数据集统计 ===")
        print(f"论文总数: {len(records)}")
        print(f"Gold citations 均值: {sum(cite_counts)/len(cite_counts):.1f}")
        print(f"Gold citations 中位数: {sorted(cite_counts)[len(cite_counts)//2]}")
        print(f"Gold citations 范围: [{min(cite_counts)}, {max(cite_counts)}]")


if __name__ == "__main__":
    main()
