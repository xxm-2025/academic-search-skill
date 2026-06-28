"""PaSa 官方框架 + GLM-5.1 adapter 的 A/B 测评入口。

这个脚本尽量复用 PaSa 官方代码路径：

- `data/raw/pasa-code/paper_agent.py`：Crawler/Search/Expand/Selector 工作流；
- `data/raw/pasa-code/utils.py`：Google/Serper 搜索、arXiv/ar5iv、PaSa zip paper DB；
- `data/raw/pasa-code/metrics.py`：官方输出 JSON 的评估口径。

唯一替换的是官方 `models.Agent`：原版加载 `pasa-7b-crawler` 和
`pasa-7b-selector` 本地模型；这里改成 GLM-5.1 OpenAI-compatible API adapter。
因此它对应的是“PaSa framework + GLM prompting”能力测试，而不是 PaSa-7B 权重测试。

运行前需要：

1. `data/raw/pasa-full` 已存在；
2. `eval/scholargym/.env` 或 `eval/pasa/.env` 里有 GLM/Zhipu key；
3. 若要完全复刻开放搜索，需要 `SERPER_API_KEY` 或 `PASA_GOOGLE_KEY`。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm
import requests

import config

sys.path.insert(0, str(config.PROJECT_ROOT / "eval/scholargym"))
from api import call_llm  # noqa: E402


PROJECT_ROOT = config.PROJECT_ROOT
PASA_CODE_DIR = PROJECT_ROOT / "data/raw/pasa-code"
PASA_DATA_DIR = PROJECT_ROOT / "data/raw/pasa-full"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


for env_path in [config.BASE_DIR / ".env", PROJECT_ROOT / "eval/scholargym/.env"]:
    if env_path.exists():
        load_dotenv(env_path, override=False)


SKILL_CONTEXT = """You are additionally following the academic-search workflow:
1. Rewrite the query across multiple academic expressions and constraints.
2. Search iteratively and use backward/forward citation-style expansion when useful.
3. Keep candidates only when title/abstract/content support the original query.
4. Do not invent papers or arXiv IDs; use only observed search/expanded papers.
"""


class GLMPaSaAgent:
    """实现 PaSa 官方 `Agent` 接口的 GLM API adapter。

    参数:
        role: `crawler` 或 `selector`。
        condition: `no_skill` 或 `with_skill`。
    返回值:
        可传入官方 `PaperAgent` 的 agent 对象。
    """

    def __init__(self, role: str, condition: str):
        self.role = role
        self.condition = condition

    def infer(self, prompt: str, sample: bool = False) -> str:
        """单条生成，兼容官方 crawler。

        参数:
            prompt: 官方 prompt。
            sample: 官方采样参数，当前忽略。
        返回值:
            适配官方正则解析格式的文本。
        """

        del sample
        adapted_prompt = self._adapt_crawler_prompt(prompt)
        return self._call(adapted_prompt)

    def batch_infer(self, prompts: list[str], batch_size: int = 8, sample: bool = False) -> list[str]:
        """批量生成，兼容官方 expand 阶段。

        参数:
            prompts: 官方 prompt 列表。
            batch_size: 批大小，当前作为并发上限。
            sample: 官方采样参数，当前忽略。
        返回值:
            每个 prompt 对应的输出文本。
        """

        del sample
        if not prompts:
            return []
        max_workers = max(1, min(batch_size, 4))
        outputs: list[str] = [""] * len(prompts)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.infer, prompt): index
                for index, prompt in enumerate(prompts)
            }
            for future in as_completed(futures):
                outputs[futures[future]] = future.result()
        return outputs

    def infer_score(self, prompts: list[str]) -> list[float]:
        """批量 True/False 打分，兼容官方 selector。

        参数:
            prompts: 官方 selector prompt 列表。
        返回值:
            True 记 1.0，False 记 0.0 的分数列表。
        """

        if not prompts:
            return []
        outputs: list[float] = []
        for prompt in prompts:
            adapted_prompt = self._adapt_selector_prompt(prompt)
            try:
                response = self._call(adapted_prompt)
                outputs.append(1.0 if self._parse_true_false(response) else 0.0)
            except Exception as error:
                logger.warning("selector infer_score failed: %s", error)
                outputs.append(0.0)
        return outputs

    def _call(self, prompt: str) -> str:
        """调用 GLM。

        参数:
            prompt: 最终 prompt。
        返回值:
            模型回复文本。
        """

        if self.condition == "with_skill":
            prompt = f"{SKILL_CONTEXT}\n\n{prompt}"
        return call_llm(prompt, config.LLM_MODEL_NAME, config.LLM_GEN_PARAMS)

    @staticmethod
    def _adapt_crawler_prompt(prompt: str) -> str:
        """增强 crawler 输出格式约束。

        参数:
            prompt: 官方 crawler prompt。
        返回值:
            带 PaSa bracket 协议说明的 prompt。
        """

        if "Please generate some mutually exclusive queries" in prompt:
            return (
                prompt
                + "\n\nOutput ONLY 3-5 search queries in this exact format, one per line:\n"
                + "[Search] query text [\n"
            )
        if "predict which sections to look at" in prompt:
            return (
                prompt
                + "\n\nOutput ONLY section names to expand in this exact format, one per line:\n"
                + "[Expand] section name [\n"
            )
        return prompt

    @staticmethod
    def _adapt_selector_prompt(prompt: str) -> str:
        """增强 selector 输出格式约束。

        参数:
            prompt: 官方 selector prompt。
        返回值:
            要求最终只输出 True/False 的 prompt。
        """

        return prompt + "\n\nAnswer with exactly one final token: True or False."

    @staticmethod
    def _parse_true_false(response: str) -> bool:
        """解析 True/False 决策。

        参数:
            response: GLM 回复。
        返回值:
            判断为 True 时返回 True。
        """

        text = response.strip().lower()
        decision_match = re.search(r"decision\s*:\s*(true|false)", text)
        if decision_match:
            return decision_match.group(1) == "true"
        if re.search(r"\btrue\b", text) and not re.search(r"\bfalse\b", text):
            return True
        return False


def prepare_official_runtime() -> Any:
    """准备 PaSa 官方运行时。

    参数:
        无。
    返回值:
        官方 PaperAgent 类。
    """

    if not PASA_CODE_DIR.exists():
        raise FileNotFoundError(f"PaSa official code not found: {PASA_CODE_DIR}")
    if not PASA_DATA_DIR.exists():
        raise FileNotFoundError(f"PaSa data not found: {PASA_DATA_DIR}")

    link_path = PASA_CODE_DIR / "data"
    if not link_path.exists():
        link_path.symlink_to(PASA_DATA_DIR, target_is_directory=True)

    sys.path.insert(0, str(PASA_CODE_DIR))
    os.chdir(PASA_CODE_DIR)

    import types

    models_module = types.ModuleType("models")
    models_module.Agent = GLMPaSaAgent
    sys.modules["models"] = models_module

    import utils  # noqa: WPS433
    from paper_agent import PaperAgent  # noqa: WPS433

    # 仅使用 SERPAPI_API_KEY 触发 SerpAPI，避免把 SERPER key 误识别成 SerpAPI key。
    serpapi_key = os.getenv("SERPAPI_API_KEY", "")
    if serpapi_key:
        utils.google_search_arxiv_id = make_serpapi_search_arxiv_id(serpapi_key)
        logger.info("PaSa Google search backend: SerpAPI")
    else:
        google_key = os.getenv("PASA_GOOGLE_KEY", os.getenv("SERPER_API_KEY", ""))
        if google_key:
            utils.GOOGLE_KEY = google_key
            logger.info("PaSa Google search backend: official Serper")
        else:
            logger.warning("未设置 SERPAPI_API_KEY 或 PASA_GOOGLE_KEY/SERPER_API_KEY；搜索阶段会失败或无结果。")

    return PaperAgent


def make_serpapi_search_arxiv_id(api_key: str) -> Any:
    """创建兼容 PaSa 官方 `google_search_arxiv_id` 的 SerpAPI backend。

    参数:
        api_key: SerpAPI API key。
    返回值:
        函数 `(query, num, end_date) -> list[str]`，返回去重后的 arxiv_id 列表。
    """

    def search_arxiv_id(query: str, num: int = 10, end_date: str | None = None) -> list[str]:
        search_query = f"{query} site:arxiv.org"
        if end_date:
            try:
                end_date_formatted = datetime.strptime(end_date, "%Y%m%d").strftime("%Y-%m-%d")
                search_query = f"{query} before:{end_date_formatted} site:arxiv.org"
            except ValueError:
                search_query = f"{query} site:arxiv.org"

        params = {
            "engine": "google",
            "q": search_query,
            "num": num,
            "api_key": api_key,
        }
        for attempt in range(3):
            try:
                response = requests.get("https://serpapi.com/search.json", params=params, timeout=30)
                response.raise_for_status()
                payload = response.json()
                arxiv_ids: list[str] = []
                for item in payload.get("organic_results", [])[:num]:
                    link = item.get("link", "")
                    match = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d+)", link)
                    if match:
                        arxiv_ids.append(match.group(1).split("v")[0])
                return list(dict.fromkeys(arxiv_ids))
            except Exception as error:
                logger.warning("SerpAPI search failed attempt %s/3 for query=%r: %s", attempt + 1, query, error)
                time.sleep(2)
        return []

    return search_arxiv_id


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL。

    参数:
        path: JSONL 路径。
    返回值:
        JSON object 列表。
    """

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def get_input_path(dataset: str) -> Path:
    """根据数据集名称获取路径。

    参数:
        dataset: `autoscholar_test` 或 `realscholar_test`。
    返回值:
        对应 JSONL 路径。
    """

    if dataset == "autoscholar_test":
        return PASA_DATA_DIR / "AutoScholarQuery/test.jsonl"
    return PASA_DATA_DIR / "RealScholarQuery/test.jsonl"


def run_one(item: dict[str, Any], index: int, args: argparse.Namespace, PaperAgent: Any, output_dir: Path) -> Path:
    """运行单条 PaSa 官方框架评估。

    参数:
        item: PaSa query 记录。
        index: 当前样本下标。
        args: CLI 参数。
        PaperAgent: 官方 PaperAgent 类。
        output_dir: 输出目录。
    返回值:
        单条 JSON 输出路径。
    """

    end_date = item["source_meta"]["published_time"]
    end_date = datetime.strptime(end_date, "%Y%m%d") - timedelta(days=7)
    end_date_str = end_date.strftime("%Y%m%d")

    agent = PaperAgent(
        user_query=item["question"],
        crawler=GLMPaSaAgent("crawler", args.condition),
        selector=GLMPaSaAgent("selector", args.condition),
        end_date=end_date_str,
        prompts_path=str(PASA_CODE_DIR / "agent_prompt.json"),
        expand_layers=args.expand_layers,
        search_queries=args.search_queries,
        search_papers=args.search_papers,
        expand_papers=args.expand_papers,
        threads_num=args.threads_num,
    )
    agent.root.extra["answer"] = item.get("answer", [])
    agent.root.extra["answer_arxiv_id"] = item.get("answer_arxiv_id", [])
    agent.root.extra["qid"] = item.get("qid", f"idx_{index}")
    agent.run()

    output_path = output_dir / f"{index}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(agent.root.todic(), file, ensure_ascii=False, indent=2)
    return output_path


def parse_args() -> argparse.Namespace:
    """解析 CLI 参数。

    参数:
        无。
    返回值:
        argparse.Namespace。
    """

    parser = argparse.ArgumentParser(description="PaSa official PaperAgent + GLM adapter eval")
    parser.add_argument("--dataset", choices=["autoscholar_test", "realscholar_test"], default="realscholar_test")
    parser.add_argument("--condition", choices=["no_skill", "with_skill"], default="no_skill")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expand-layers", type=int, default=2)
    parser.add_argument("--search-queries", type=int, default=5)
    parser.add_argument("--search-papers", type=int, default=10)
    parser.add_argument("--expand-papers", type=int, default=20)
    parser.add_argument("--threads-num", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """主入口。

    参数:
        无。
    返回值:
        无。
    """

    args = parse_args()
    PaperAgent = prepare_official_runtime()
    items = load_jsonl(get_input_path(args.dataset))
    if args.max_queries is not None:
        items = items[: args.max_queries]

    output_dir = (PROJECT_ROOT / args.output).resolve() if args.output and not Path(args.output).is_absolute() else Path(args.output) if args.output else (
        PROJECT_ROOT
        / "eval/pasa/results"
        / f"official_glm_{args.condition}_{args.dataset}_{len(items)}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(tqdm(items, desc="PaSa官方框架GLM评估")):
        output_path = output_dir / f"{index}.json"
        if args.resume and output_path.exists():
            continue
        try:
            run_one(item, index, args, PaperAgent, output_dir)
        except Exception as error:
            logger.exception("PaSa official query %s failed: %s", index, error)
            with output_path.open("w", encoding="utf-8") as file:
                json.dump({"error": str(error), "extra": {"answer": item.get("answer", [])}}, file, ensure_ascii=False, indent=2)

    logger.info("PaSa official GLM run saved to %s", output_dir)


if __name__ == "__main__":
    main()

