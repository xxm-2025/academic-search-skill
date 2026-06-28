"""Related Work Benchmark - 搜索工具层。

为 agent_eval.py 提供搜索能力，模拟 agent 的 function calling 工具调用。
包含：
  - Semantic Scholar API 封装（论文搜索 / 详情 / 前向引用 / 反向引用）
  - SERP 网络搜索（SerpAPI Google Scholar / Tavily）
  - OpenAI function calling 的 tool schema 定义
  - 统一的 tool dispatcher

调用链: agent_eval.py → dispatch_tool() → 具体 API 封装 → 返回 JSON 字符串
"""

import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from typing import Any, Optional

import requests

import config

logger = logging.getLogger(__name__)

# =============================================================================
# OpenAI Function Calling Tool Schemas
# =============================================================================

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": (
                "Search for academic papers on Semantic Scholar. "
                "Returns titles, abstracts, years, citation counts, and paper IDs. "
                "Use this as the primary tool to find relevant literature."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (e.g. 'chain of thought reasoning large language models')",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return (1-20)",
                        "default": 10,
                    },
                    "year": {
                        "type": "string",
                        "description": "Year filter, e.g. '2024-2026' or '2025'",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_paper_details",
            "description": (
                "Get detailed metadata for a specific paper by Semantic Scholar ID, DOI, or arXiv ID. "
                "Use after search_papers to get full abstract or verify a paper."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": (
                            "Semantic Scholar paper ID (40-char hex), "
                            "or prefixed ID like 'DOI:10.xxx' or 'ArXiv:2401.12345'"
                        ),
                    },
                },
                "required": ["paper_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_paper_citations",
            "description": (
                "Get papers that cite a given paper (forward citations). "
                "Useful for finding follow-up work and recent extensions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "Semantic Scholar paper ID",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max citing papers to return (1-50)",
                        "default": 20,
                    },
                },
                "required": ["paper_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_paper_references",
            "description": (
                "Get papers referenced by a given paper (backward citations / bibliography). "
                "Useful for tracing foundational and related prior work."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "Semantic Scholar paper ID",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max referenced papers to return (1-50)",
                        "default": 20,
                    },
                },
                "required": ["paper_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web (Google Scholar via SerpAPI or Tavily). "
                "Use as a supplement when Semantic Scholar doesn't return enough results, "
                "or to find very recent / non-indexed papers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Web search query",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# =============================================================================
# Rate Limiter
# =============================================================================

class _RateLimiter:
    """带熔断器的限流器：连续 N 次 429 后直接短路，不再请求。"""

    def __init__(self, min_interval: float = 1.5, circuit_break_after: int = 5):
        self._min_interval = min_interval
        self._last_call = 0.0
        self._consecutive_429 = 0
        self._circuit_broken = False
        self._circuit_break_threshold = circuit_break_after

    def wait(self) -> None:
        now = time.time()
        elapsed = now - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call = time.time()

    def record_429(self) -> None:
        self._consecutive_429 += 1
        if self._consecutive_429 >= self._circuit_break_threshold:
            self._circuit_broken = True
            logger.warning("S2 API 熔断：连续 429 次数过多，后续请求将直接返回错误")

    def record_success(self) -> None:
        self._consecutive_429 = 0
        self._circuit_broken = False

    @property
    def is_broken(self) -> bool:
        return self._circuit_broken


_s2_limiter = _RateLimiter(config.S2_RATE_LIMIT_DELAY)


# =============================================================================
# Semantic Scholar API
# =============================================================================

_S2_PAPER_FIELDS = (
    "title,abstract,year,citationCount,externalIds,"
    "authors,venue,url,openAccessPdf,publicationDate"
)

_OPENALEX_FIELDS = (
    "id,title,abstract_inverted_index,publication_year,cited_by_count,"
    "authorships,primary_location,"
    "ids,referenced_works"
)


def _s2_headers() -> dict[str, str]:
    """构建 S2 API 请求头（含可选 API key）。"""
    headers: dict[str, str] = {"Accept": "application/json"}
    key = config.S2_API_KEY or os.getenv("S2_API_KEY", "")
    if key:
        headers["x-api-key"] = key
    return headers


def _s2_request(url: str, params: Optional[dict] = None, max_retries: int = 5) -> dict:
    """带重试、退避和熔断的 S2 API 请求。

    参数:
        url: API endpoint URL
        params: 查询参数
        max_retries: 最大重试次数

    返回:
        JSON 响应字典

    异常:
        RuntimeError: 熔断或重试耗尽时抛出（让上层返回 error 给 LLM）
    """
    if _s2_limiter.is_broken:
        raise RuntimeError(
            "Semantic Scholar API is rate-limited (429). "
            "Please set S2_API_KEY in .env for higher limits, "
            "or use web_search as a fallback."
        )

    for attempt in range(max_retries):
        _s2_limiter.wait()
        try:
            resp = requests.get(url, params=params, headers=_s2_headers(), timeout=30)
            if resp.status_code == 429:
                _s2_limiter.record_429()
                if _s2_limiter.is_broken:
                    raise RuntimeError(
                        "Semantic Scholar API rate limit exceeded. "
                        "All S2 tools are temporarily unavailable. "
                        "Use web_search instead, or proceed to write Related Work "
                        "based on papers you've already found."
                    )
                wait = 2 ** attempt + 1
                logger.warning(f"S2 API 429, 等待 {wait}s ({attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            _s2_limiter.record_success()
            return resp.json()
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                logger.warning(f"S2 API timeout ({attempt+1}/{max_retries})")
                time.sleep(2)
                continue
            raise RuntimeError("Semantic Scholar API timeout. Try web_search instead.")
        except requests.exceptions.HTTPError as e:
            if attempt < max_retries - 1 and resp.status_code >= 500:
                logger.warning(f"S2 API {resp.status_code}, retrying ({attempt+1}/{max_retries})")
                time.sleep(2)
                continue
            raise RuntimeError(f"Semantic Scholar API error: {e}")
    raise RuntimeError("Semantic Scholar API unavailable after retries.")


def _format_paper(p: dict) -> dict[str, Any]:
    """将 S2 API 返回的 paper 对象格式化为精简结构。"""
    return {
        "paper_id": p.get("paperId", ""),
        "title": p.get("title", ""),
        "abstract": (p.get("abstract") or "")[:500],
        "year": p.get("year"),
        "citation_count": p.get("citationCount", 0),
        "authors": ", ".join(
            a.get("name", "") for a in (p.get("authors") or [])[:5]
        ),
        "venue": p.get("venue", ""),
        "url": p.get("url", ""),
    }


def _openalex_headers() -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    return headers


def _openalex_params(params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(params or {})
    mailto = config.OPENALEX_MAILTO or os.getenv("OPENALEX_MAILTO", "")
    if mailto and "mailto" not in merged:
        merged["mailto"] = mailto
    return merged


def _openalex_request(url: str, params: Optional[dict] = None, max_retries: int = 8) -> dict:
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                url,
                params=_openalex_params(params),
                headers=_openalex_headers(),
                timeout=30,
            )
            if resp.status_code == 429:
                if attempt < max_retries - 1:
                    wait = 10 * (2 ** attempt)  # Exponential backoff: 10, 20, 40, 80...
                    logger.warning(f"OpenAlex API 429, 等待 {wait}s ({attempt+1}/{max_retries})")
                    time.sleep(wait)
                    continue
                else:
                    logger.error("OpenAlex API 429 max retries exceeded.")
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                logger.warning(f"OpenAlex API timeout, retrying ({attempt+1}/{max_retries})")
                time.sleep(3)
                continue
            raise RuntimeError("OpenAlex API timeout.")
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"OpenAlex API error: {e}, retrying ({attempt+1}/{max_retries})")
                time.sleep(3)
                continue
            raise RuntimeError(f"OpenAlex API unavailable: {e}")
    raise RuntimeError("OpenAlex API unavailable after retries.")


def _decode_openalex_abstract(abstract_index: Optional[dict[str, list[int]]]) -> str:
    if not abstract_index:
        return ""
    positions: list[tuple[int, str]] = []
    for token, idxs in abstract_index.items():
        for idx in idxs:
            positions.append((idx, token))
    if not positions:
        return ""
    positions.sort(key=lambda x: x[0])
    return " ".join(token for _, token in positions)


def _format_openalex_work(work: dict[str, Any]) -> dict[str, Any]:
    openalex_id = str(work.get("id", ""))
    paper_id = openalex_id.rsplit("/", 1)[-1] if openalex_id else ""

    ids = work.get("ids") or {}
    doi = ids.get("doi", "")
    arxiv = ids.get("arxiv", "")

    authorships = work.get("authorships") or []
    authors = ", ".join(
        (a.get("author") or {}).get("display_name", "") for a in authorships[:5]
    )

    url = ""
    primary_location = work.get("primary_location") or {}
    if primary_location.get("landing_page_url"):
        url = primary_location.get("landing_page_url", "")
    elif openalex_id:
        url = openalex_id

    venue = ""
    source = (primary_location.get("source") or {})
    if source.get("display_name"):
        venue = source.get("display_name", "")

    external = []
    if doi:
        external.append(doi)
    if arxiv:
        external.append(arxiv)
    if external and paper_id:
        paper_id = f"{paper_id}|{'|'.join(external)}"

    return {
        "paper_id": paper_id,
        "title": work.get("title", "") or "",
        "abstract": _decode_openalex_abstract(work.get("abstract_inverted_index"))[:500],
        "year": work.get("publication_year"),
        "citation_count": work.get("cited_by_count", 0),
        "authors": authors,
        "venue": venue,
        "url": url,
    }


def _normalize_openalex_id(paper_id: str) -> str:
    core = paper_id.split("|", 1)[0]
    if core.startswith("https://openalex.org/"):
        work_id = core.rsplit("/", 1)[-1]
        return f"{config.OPENALEX_BASE_URL}/works/{work_id}"
    if core.startswith("http://") or core.startswith("https://"):
        return core
    if core.startswith("W") and core[1:].isdigit():
        return f"{config.OPENALEX_BASE_URL}/works/{core}"
    return core


def _parse_year_range_for_openalex(year: Optional[str]) -> Optional[str]:
    if not year:
        return None
    y = year.strip()
    if "-" in y:
        parts = y.split("-", 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return f"from_publication_date:{parts[0]}-01-01,to_publication_date:{parts[1]}-12-31"
    if y.isdigit():
        return f"from_publication_date:{y}-01-01,to_publication_date:{y}-12-31"
    return None


def _arxiv_search(query: str, limit: int = 5) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": min(max(limit, 1), 10),
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            timeout=20,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        papers: list[dict[str, Any]] = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip().replace("\n", " ")
            summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip().replace("\n", " ")
            entry_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "")
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
            authors = [a.findtext("atom:name", default="", namespaces=ns) or "" for a in entry.findall("atom:author", ns)]
            arxiv_id = entry_id.rsplit("/", 1)[-1] if entry_id else ""
            papers.append(
                {
                    "paper_id": f"ArXiv:{arxiv_id}" if arxiv_id else entry_id,
                    "title": title,
                    "abstract": summary[:500],
                    "year": year,
                    "citation_count": 0,
                    "authors": ", ".join(authors[:5]),
                    "venue": "arXiv",
                    "url": entry_id,
                }
            )
        return papers
    except Exception as e:
        logger.warning(f"arXiv search failed: {e}")
        return []


def _choose_search_backend() -> str:
    backend = config.SEARCH_BACKEND
    if backend not in {"auto", "s2", "openalex"}:
        return "auto"
    if backend == "auto":
        return "s2" if (config.S2_API_KEY or os.getenv("S2_API_KEY", "")) else "openalex"
    return backend


def search_papers(query: str, limit: int = 10, year: Optional[str] = None) -> str:
    """在 Semantic Scholar 上搜索论文。

    参数:
        query: 搜索查询
        limit: 最大返回数 (1-20)
        year: 年份过滤器 (如 '2024-2026')

    返回:
        JSON 字符串，含 total 和 papers 列表
    """
    backend = _choose_search_backend()
    try:
        if backend == "s2":
            params: dict[str, Any] = {
                "query": query,
                "limit": min(max(limit, 1), 20),
                "fields": _S2_PAPER_FIELDS,
            }
            if year:
                params["year"] = year
            data = _s2_request(f"{config.S2_BASE_URL}/paper/search", params=params)
            papers = [_format_paper(p) for p in (data.get("data") or [])]
            return json.dumps({"total": data.get("total", 0), "papers": papers}, ensure_ascii=False)

        # OpenAlex + arXiv fallback
        oa_limit = min(max(limit, 1), 20)
        filters = _parse_year_range_for_openalex(year)
        oa_params: dict[str, Any] = {
            "search": query,
            "per-page": oa_limit,
            "select": _OPENALEX_FIELDS,
        }
        if filters:
            oa_params["filter"] = filters
        data = _openalex_request(f"{config.OPENALEX_BASE_URL}/works", params=oa_params)
        oa_papers = [_format_openalex_work(w) for w in (data.get("results") or [])]
        ax_papers: list[dict[str, Any]] = []
        if config.ENABLE_ARXIV_FALLBACK:
            ax_papers = _arxiv_search(query, limit=min(5, oa_limit))

        merged: list[dict[str, Any]] = []
        seen_titles: set[str] = set()
        for p in oa_papers + ax_papers:
            t = (p.get("title") or "").strip().lower()
            if not t or t in seen_titles:
                continue
            seen_titles.add(t)
            merged.append(p)
            if len(merged) >= oa_limit:
                break

        return json.dumps({"total": data.get("meta", {}).get("count", len(merged)), "papers": merged}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"search_papers failed: {e}")
        return json.dumps({"error": str(e), "total": 0, "papers": []})


def get_paper_details(paper_id: str) -> str:
    """获取论文详细信息。

    参数:
        paper_id: S2 paper ID / DOI / arXiv ID

    返回:
        JSON 字符串，含论文详细元数据
    """
    backend = _choose_search_backend()
    try:
        if backend == "s2":
            data = _s2_request(
                f"{config.S2_BASE_URL}/paper/{paper_id}",
                params={"fields": _S2_PAPER_FIELDS},
            )
            return json.dumps(_format_paper(data), ensure_ascii=False)

        normalized = _normalize_openalex_id(paper_id)
        if normalized.startswith(f"{config.OPENALEX_BASE_URL}/works/"):
            data = _openalex_request(normalized, params={"select": _OPENALEX_FIELDS})
            return json.dumps(_format_openalex_work(data), ensure_ascii=False)
        if normalized.startswith("DOI:"):
            doi = normalized.replace("DOI:", "", 1)
            data = _openalex_request(
                f"{config.OPENALEX_BASE_URL}/works",
                params={"filter": f"doi:https://doi.org/{doi}", "per-page": 1, "select": _OPENALEX_FIELDS},
            )
            results = data.get("results") or []
            if results:
                return json.dumps(_format_openalex_work(results[0]), ensure_ascii=False)
        return json.dumps({"error": f"Unsupported paper_id for OpenAlex backend: {paper_id}", "paper_id": paper_id})
    except Exception as e:
        logger.error(f"get_paper_details failed for {paper_id}: {e}")
        return json.dumps({"error": str(e), "paper_id": paper_id})


def get_paper_citations(paper_id: str, limit: int = 20) -> str:
    """获取引用某论文的后续工作（前向引用）。

    参数:
        paper_id: S2 paper ID
        limit: 最大返回数 (1-50)

    返回:
        JSON 字符串，含 citing papers 列表
    """
    backend = _choose_search_backend()
    try:
        if backend == "s2":
            data = _s2_request(
                f"{config.S2_BASE_URL}/paper/{paper_id}/citations",
                params={"fields": _S2_PAPER_FIELDS, "limit": min(max(limit, 1), 50)},
            )
            papers = []
            for item in (data.get("data") or []):
                citing = item.get("citingPaper", {})
                if citing.get("title"):
                    papers.append(_format_paper(citing))
            return json.dumps({"citations": papers, "count": len(papers)}, ensure_ascii=False)

        normalized = _normalize_openalex_id(paper_id)
        if not normalized.startswith(f"{config.OPENALEX_BASE_URL}/works/W"):
            return json.dumps({"error": f"Unsupported paper_id for OpenAlex citations: {paper_id}", "citations": []})
        work_id = normalized.rsplit("/", 1)[-1]
        data = _openalex_request(
            f"{config.OPENALEX_BASE_URL}/works",
            params={
                "filter": f"cites:{work_id}",
                "per-page": min(max(limit, 1), 50),
                "select": _OPENALEX_FIELDS,
            },
        )
        papers = [_format_openalex_work(w) for w in (data.get("results") or [])]
        return json.dumps({"citations": papers, "count": len(papers)}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"get_paper_citations failed for {paper_id}: {e}")
        return json.dumps({"error": str(e), "citations": []})


def get_paper_references(paper_id: str, limit: int = 20) -> str:
    """获取某论文引用的文献（反向引用 / 参考文献）。

    参数:
        paper_id: S2 paper ID
        limit: 最大返回数 (1-50)

    返回:
        JSON 字符串，含 referenced papers 列表
    """
    backend = _choose_search_backend()
    try:
        if backend == "s2":
            data = _s2_request(
                f"{config.S2_BASE_URL}/paper/{paper_id}/references",
                params={"fields": _S2_PAPER_FIELDS, "limit": min(max(limit, 1), 50)},
            )
            papers = []
            for item in (data.get("data") or []):
                ref = item.get("citedPaper", {})
                if ref.get("title"):
                    papers.append(_format_paper(ref))
            return json.dumps({"references": papers, "count": len(papers)}, ensure_ascii=False)

        normalized = _normalize_openalex_id(paper_id)
        if not normalized.startswith(f"{config.OPENALEX_BASE_URL}/works/"):
            return json.dumps({"error": f"Unsupported paper_id for OpenAlex references: {paper_id}", "references": []})
        work = _openalex_request(normalized, params={"select": "referenced_works"})
        ref_ids = (work.get("referenced_works") or [])[: min(max(limit, 1), 50)]
        if not ref_ids:
            return json.dumps({"references": [], "count": 0}, ensure_ascii=False)

        filters = "|".join(rid.rsplit("/", 1)[-1] for rid in ref_ids if rid)
        data = _openalex_request(
            f"{config.OPENALEX_BASE_URL}/works",
            params={
                "filter": f"openalex:{filters}",
                "per-page": len(ref_ids),
                "select": _OPENALEX_FIELDS,
            },
        )
        papers = [_format_openalex_work(w) for w in (data.get("results") or [])]
        return json.dumps({"references": papers, "count": len(papers)}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"get_paper_references failed for {paper_id}: {e}")
        return json.dumps({"error": str(e), "references": []})


# =============================================================================
# Web Search (SERP)
# =============================================================================

def _serpapi_search(query: str) -> str:
    """通过 SerpAPI Google Scholar 搜索。"""
    api_key = config.SERP_API_KEY or os.getenv("SERP_API_KEY", "")
    if not api_key:
        return json.dumps({
            "error": "SERP_API_KEY not configured. Set it in .env to enable web search.",
            "results": [],
        })

    try:
        resp = requests.get(
            "https://serpapi.com/search",
            params={
                "q": query,
                "engine": "google_scholar",
                "api_key": api_key,
                "num": 10,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("organic_results", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("snippet", "")[:300],
                "link": item.get("link", ""),
                "cited_by_count": (item.get("inline_links", {}).get("cited_by", {}).get("total", 0)),
                "publication_info": item.get("publication_info", {}).get("summary", ""),
            })
        return json.dumps({"results": results}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"SerpAPI search failed: {e}")
        return json.dumps({"error": str(e), "results": []})


def _tavily_search(query: str) -> str:
    """通过 Tavily API 搜索。"""
    api_key = config.TAVILY_API_KEY or os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return json.dumps({
            "error": "TAVILY_API_KEY not configured.",
            "results": [],
        })

    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "query": f"academic paper {query}",
                "api_key": api_key,
                "max_results": 10,
                "search_depth": "advanced",
                "include_domains": [
                    "arxiv.org", "semanticscholar.org", "aclanthology.org",
                    "openreview.net", "proceedings.neurips.cc",
                ],
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("content", "")[:300],
                "link": item.get("url", ""),
            })
        return json.dumps({"results": results}, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return json.dumps({"error": str(e), "results": []})


def web_search(query: str) -> str:
    """网络搜索学术信息，根据配置选择后端。

    参数:
        query: 搜索查询

    返回:
        JSON 字符串，含搜索结果列表
    """
    backend = config.SERP_BACKEND.lower()
    if backend == "tavily":
        return _tavily_search(query)
    return _serpapi_search(query)


# =============================================================================
# Tool Dispatcher
# =============================================================================

_TOOL_REGISTRY: dict[str, callable] = {
    "search_papers": lambda args: search_papers(
        query=args["query"],
        limit=args.get("limit", 10),
        year=args.get("year"),
    ),
    "get_paper_details": lambda args: get_paper_details(
        paper_id=args["paper_id"],
    ),
    "get_paper_citations": lambda args: get_paper_citations(
        paper_id=args["paper_id"],
        limit=args.get("limit", 20),
    ),
    "get_paper_references": lambda args: get_paper_references(
        paper_id=args["paper_id"],
        limit=args.get("limit", 20),
    ),
    "web_search": lambda args: web_search(
        query=args["query"],
    ),
}


def dispatch_tool(tool_name: str, arguments_json: str) -> str:
    """根据工具名和参数 JSON 分发调用，返回结果字符串。

    参数:
        tool_name: 工具名 (如 'search_papers')
        arguments_json: OpenAI function calling 返回的参数 JSON 字符串

    返回:
        工具执行结果的 JSON 字符串
    """
    try:
        args = json.loads(arguments_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON arguments: {e}"})

    handler = _TOOL_REGISTRY.get(tool_name)
    if not handler:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    try:
        return handler(args)
    except Exception as e:
        logger.error(f"Tool {tool_name} execution failed: {e}")
        return json.dumps({"error": f"Tool execution failed: {e}"})
