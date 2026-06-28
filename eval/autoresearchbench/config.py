"""AutoResearchBench 测评环境配置。

评估"谜语式"深度学术搜索能力 - 根据复杂描述找到特定论文。
支持 GLM-5.1 API 和可选的 arXiv/Semantic Scholar 搜索。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 配置
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    # fallback 到 scholargym 的配置
    fallback_env = Path(__file__).parent.parent / "scholargym" / ".env"
    if fallback_env.exists():
        load_dotenv(fallback_env)

# =============================================================================
# 数据路径
# =============================================================================
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent.parent

BENCHMARK_PATH = os.getenv(
    "ARB_BENCHMARK_PATH",
    str(PROJECT_ROOT / "data/raw/autoresearchbench/AutoResearchBench.jsonl")
)

# =============================================================================
# LLM 配置
# =============================================================================
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "glm-5.1")

LLM_GEN_PARAMS = {
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "4096")),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
    "top_p": float(os.getenv("LLM_TOP_P", "1")),
    "stream": False,
}

# =============================================================================
# 搜索配置
# =============================================================================
# 搜索方式: arxiv, semantic_scholar, llm_only
SEARCH_METHOD = os.getenv("ARB_SEARCH_METHOD", "llm_only")
MAX_SEARCH_RESULTS = int(os.getenv("ARB_MAX_SEARCH_RESULTS", "20"))
MAX_ITERATIONS = int(os.getenv("ARB_MAX_ITERATIONS", "3"))

# =============================================================================
# 输出配置
# =============================================================================
EVAL_BASE_DIR = str(BASE_DIR / "results")
LOG_DIR = str(BASE_DIR / "logs")

# =============================================================================
# Debug
# =============================================================================
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
