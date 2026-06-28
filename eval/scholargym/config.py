"""ScholarGym 测评环境配置。

基于 ScholarGym 官方配置，适配 GLM-5.1 API。
支持通过环境变量或 .env 文件配置。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 配置
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# =============================================================================
# 数据路径
# =============================================================================
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent.parent

PAPER_DB_PATH = os.getenv(
    "PAPER_DB_PATH",
    str(PROJECT_ROOT / "data/raw/scholargym-full/scholargym_paper_db.json")
)
BENCHMARK_PATH = os.getenv(
    "BENCHMARK_PATH",
    str(PROJECT_ROOT / "data/raw/scholargym-full/scholargym_bench.jsonl")
)

# =============================================================================
# 索引路径
# =============================================================================
INDEX_DIR = BASE_DIR / "data"
BM25_PATH = os.getenv("BM25_PATH", str(INDEX_DIR / "bm25_index.pkl"))
FAISS_PATH_PREFIX = os.getenv("FAISS_PATH_PREFIX", str(INDEX_DIR / "faiss_index"))

# =============================================================================
# LLM 配置
# =============================================================================
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "glm-5.1")
IS_LOCAL_LLM = os.getenv("IS_LOCAL_LLM", "false").lower() == "true"

LLM_GEN_PARAMS = {
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
    "top_p": float(os.getenv("LLM_TOP_P", "1")),
    "stream": False,
}

# =============================================================================
# 检索配置
# =============================================================================
DEFAULT_SEARCH_METHOD = os.getenv("EVAL_SEARCH_METHOD", "bm25")
BM25_SEARCH_TOP_K = int(os.getenv("BM25_SEARCH_TOP_K", "10"))
VECTOR_SEARCH_TOP_K = int(os.getenv("VECTOR_SEARCH_TOP_K", "10"))

# =============================================================================
# 评估配置
# =============================================================================
EVAL_MAX_ITERATIONS = int(os.getenv("EVAL_MAX_ITERATIONS", "5"))
EVAL_TOP_K_VALUES = [5, 10, 20]
GT_RANK_CUTOFF = 100

# Deep Research 配置
MAX_RESULTS_PER_QUERY = 10
ENABLE_LLM_FILTERING = True
LLM_FILTERING_BATCH_SIZE = 5
BROWSER_MODE = "NONE"  # PRE_ENRICH, REFRESH, INCREMENTAL, NONE
ENABLE_SUMMARIZATION = False
ENABLE_REASONING = True

# =============================================================================
# 输出配置
# =============================================================================
EVAL_BASE_DIR = str(BASE_DIR / "results")
LOG_DIR = str(BASE_DIR / "logs")

# =============================================================================
# Corpus 统计
# =============================================================================
TOTAL_PAPER_NUM = 570205

# =============================================================================
# Debug
# =============================================================================
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
SAVE_AGENT_TRACES = os.getenv("SAVE_AGENT_TRACES", "false").lower() == "true"
