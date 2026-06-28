"""PaSa 测评环境配置。

本文件集中管理 PaSa 数据路径、BM25 索引路径和 GLM-5.1 API 参数。
运行时假设 pwd 是项目根目录。配置会优先加载 `eval/pasa/.env`，如果不存在则
复用 `eval/scholargym/.env`，这样 PaSa/ScholarGym 可以共享同一套 GLM key。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent.parent

for env_path in [BASE_DIR / ".env", PROJECT_ROOT / "eval/scholargym/.env"]:
    if env_path.exists():
        load_dotenv(env_path, override=False)

PASA_DATA_DIR = Path(os.getenv("PASA_DATA_DIR", str(PROJECT_ROOT / "data/raw/pasa-full")))
PAPER_DB_PATH = Path(os.getenv("PASA_PAPER_DB_PATH", str(PASA_DATA_DIR / "paper_database/id2paper.json")))
AUTOSCHOLAR_TEST_PATH = Path(os.getenv("PASA_AUTOSCHOLAR_TEST_PATH", str(PASA_DATA_DIR / "AutoScholarQuery/test.jsonl")))
REALSCHOLAR_TEST_PATH = Path(os.getenv("PASA_REALSCHOLAR_TEST_PATH", str(PASA_DATA_DIR / "RealScholarQuery/test.jsonl")))

INDEX_DIR = BASE_DIR / "data"
BM25_PATH = Path(os.getenv("PASA_BM25_PATH", str(INDEX_DIR / "title_bm25_index.pkl")))

EVAL_BASE_DIR = BASE_DIR / "results"
LOG_DIR = BASE_DIR / "logs"

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "glm-5.1")
LLM_GEN_PARAMS = {
    "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
    "top_p": float(os.getenv("LLM_TOP_P", "1")),
    "stream": False,
}

