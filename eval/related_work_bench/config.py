"""Related Work Benchmark 配置。

评测 LLM 基于论文 title+abstract 生成 Related Work 时，
citation 集合与原文 gold citations 的 precision/recall/F1。
支持两种模式：
  - baseline: 纯参数知识生成 (run_eval.py)
  - agent: 搜索增强生成，带 S2/SERP function calling (agent_eval.py)
"""

import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# =============================================================================
# 路径
# =============================================================================
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

SKILL_DIR = PROJECT_ROOT / "academic-search"
WRITE_RW_SKILL_PATH = SKILL_DIR / "write-related-work.md"
SEARCH_SKILL_PATH = Path(os.getenv(
    "SEARCH_SKILL_PATH",
    str(Path.home() / ".cursor/skills/academic-search/SKILL.md"),
))

# =============================================================================
# HuggingFace 数据集
# =============================================================================
HF_ICLR_DATASET = "davidheineman/iclr-2026"
HF_ICLR_SPLIT = "main"

# =============================================================================
# 论文筛选
# =============================================================================
MIN_CITATIONS_IN_RW = 3
MIN_REFERENCES = 5

RELATED_WORK_SECTION_NAMES = [
    "related work",
    "related works",
    "prior work",
    "background and related work",
    "related work and background",
    "background",
]

# =============================================================================
# LLM
# =============================================================================
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-4o")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# =============================================================================
# Citation 匹配
# =============================================================================
FUZZY_MATCH_THRESHOLD = int(os.getenv("FUZZY_MATCH_THRESHOLD", "85"))

# =============================================================================
# 评测
# =============================================================================
MAX_PAPERS = int(os.getenv("MAX_PAPERS", "0"))  # 0 = 全量
EVAL_WORKERS = int(os.getenv("EVAL_WORKERS", "4"))

# =============================================================================
# Semantic Scholar API
# =============================================================================
S2_API_KEY = os.getenv("S2_API_KEY", "")
S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
S2_RATE_LIMIT_DELAY = float(os.getenv("S2_RATE_LIMIT_DELAY", "1.5"))

# =============================================================================
# Search Backend
# =============================================================================
# auto: 有 S2 key 时优先 S2，否则走 OpenAlex + arXiv
# s2: 强制 Semantic Scholar
# openalex: 强制 OpenAlex (+ arXiv 补充检索)
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "auto").lower()
OPENALEX_BASE_URL = os.getenv("OPENALEX_BASE_URL", "https://api.openalex.org")
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "")
ENABLE_ARXIV_FALLBACK = os.getenv("ENABLE_ARXIV_FALLBACK", "0") in {"1", "true", "yes"}

# =============================================================================
# SERP (Web Search) - 支持 SerpAPI / Tavily
# =============================================================================
SERP_BACKEND = os.getenv("SERP_BACKEND", "serpapi")  # serpapi | tavily
SERP_API_KEY = os.getenv("SERP_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# =============================================================================
# Agent 模式配置
# =============================================================================
AGENT_MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "15"))
AGENT_MAX_SEARCH_RESULTS = int(os.getenv("AGENT_MAX_SEARCH_RESULTS", "10"))

# =============================================================================
# OpenReview (通用会议数据采集)
# =============================================================================
OPENREVIEW_VENUES: dict[str, dict] = {
    "ICLR 2026": {
        "source": "huggingface",
        "hf_dataset": "davidheineman/iclr-2026",
        "hf_split": "main",
    },
    "ICML 2025": {
        "source": "openreview",
        "venue_id": "ICML.cc/2025/Conference",
        "venue_match": "ICML",
    },
    "NeurIPS 2025": {
        "source": "openreview",
        "venue_id": "NeurIPS.cc/2025/Conference",
        "venue_match": "NeurIPS",
    },
    "ACL 2025": {
        "source": "openreview",
        "venue_id": "aclweb.org/ACL/2025/Conference",
        "venue_match": "ACL",
    },
}
