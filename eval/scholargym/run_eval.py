"""ScholarGym 官方代码复用启动器。

本脚本不重写官方 Planner、Selector、DeepResearchWorkflow 和指标逻辑，而是直接
复用 `data/raw/scholargym-code/code/` 下的官方实现。这里仅做本地适配：
加载 GLM `.env`、把已有 BM25 pickle 适配为官方 RAG 接口、支持 smoke test /
前 N 条切片 / A-B skill 注入 / `--save-every` 周期性保存 / `--resume` 续跑。
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import pickle
import re
import shutil
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_EVAL_DIR = Path(__file__).resolve().parent
OFFICIAL_CODE_DIR = PROJECT_ROOT / "data/raw/scholargym-code/code"

load_dotenv(LOCAL_EVAL_DIR / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class LocalPaths:
    """本地 ScholarGym 路径集合。

    参数:
        paper_db: 570K paper database JSON 路径。
        benchmark: query benchmark JSONL 路径。
        bm25: 已构建 BM25 pickle 路径。
        output_base: 结果输出根目录。
        log_dir: 日志目录。
    返回值:
        LocalPaths 实例。
    """

    paper_db: Path
    benchmark: Path
    bm25: Path
    output_base: Path
    log_dir: Path


class LocalBM25CitationRAGSystem:
    """兼容官方 `CitationRAGSystem` 的本地 BM25 shim。

    参数:
        embedding_model_path: 官方构造参数，BM25 模式下忽略。
        device: 官方构造参数，BM25 模式下忽略。
        search_method: 检索方式；当前 runner 固定使用 bm25。
    返回值:
        可供官方 workflow 调用的 RAG system 对象。
    """

    def __init__(self, embedding_model_path: str = "", device: str = "cpu", search_method: str = "bm25"):
        del embedding_model_path, device
        self.search_method = "bm25" if search_method != "bm25" else search_method
        self.bm25_index: Optional[BM25Okapi] = None
        self.paper_metadata: dict[str, dict[str, Any]] = {}
        self.bm25_index_to_id: dict[int, str] = {}
        self.bm25_id_to_index: dict[str, int] = {}

    def load_or_build_indices(self, paper_db_path: str, faiss_path: str, bm25_path: str, rebuild: bool = False) -> None:
        """加载本地 BM25 索引。

        参数:
            paper_db_path: paper database JSON 路径。
            faiss_path: 官方参数，BM25 模式下忽略。
            bm25_path: BM25 pickle 路径，支持本项目 schema 和官方 schema。
            rebuild: 是否重建索引；本 shim 不负责重建。
        返回值:
            无。
        """

        del faiss_path
        if rebuild:
            raise NotImplementedError("请先运行 eval/scholargym/build_bm25_index.py 构建索引")

        with open(paper_db_path, "r", encoding="utf-8") as file:
            paper_db: dict[str, dict[str, Any]] = json.load(file)
        with open(bm25_path, "rb") as file:
            data = pickle.load(file)

        if "bm25" in data and "arxiv_ids" in data:
            self.bm25_index = data["bm25"]
            arxiv_ids = list(data["arxiv_ids"])
            self.bm25_index_to_id = {index: arxiv_id for index, arxiv_id in enumerate(arxiv_ids)}
            self.bm25_id_to_index = {arxiv_id: index for index, arxiv_id in enumerate(arxiv_ids)}
            self.paper_metadata = {
                arxiv_id: self._normalize_metadata(arxiv_id, paper_db.get(arxiv_id, {}))
                for arxiv_id in arxiv_ids
            }
        elif "bm25_index" in data:
            self.bm25_index = data["bm25_index"]
            self.paper_metadata = data["paper_metadata"]
            self.bm25_id_to_index = data["id_to_index"]
            self.bm25_index_to_id = data["index_to_id"]
        else:
            raise ValueError(f"无法识别 BM25 schema: {bm25_path}")

        logger.info("BM25 shim 已加载：%s 篇论文", len(self.bm25_index_to_id))

    def search_citations_bm25(
        self,
    query: str,
    top_k: int = 10,
        offset: int = 0,
        before_date: Optional[str] = None,
        gt_arxiv_ids: Optional[set[str]] = None,
        debug: bool = True,
        exclude_arxiv_ids: Optional[set[str]] = None,
    ) -> tuple[list[tuple[str, float, dict[str, Any]]], dict[str, dict[str, int]]]:
        """按官方接口执行 BM25 检索。

        参数:
            query: 检索文本。
            top_k: 返回候选数。
            offset: 分页偏移。
            before_date: 日期约束，通常为 YYYY-MM。
            gt_arxiv_ids: ground truth arXiv ID，用于 rank 统计。
            debug: 是否计算 rank_dict。
            exclude_arxiv_ids: 已选论文 ID，继续检索时排除。
        返回值:
            `(results, rank_dict)`，results 为 `(paper_id, score, metadata)` 列表。
        """

        if self.bm25_index is None:
            raise ValueError("BM25 index not loaded")

        tokens = re.findall(r"\b[a-z]+\b", query.lower())
        if not tokens:
            return [], {}

        scores = self.bm25_index.get_scores(tokens)
        exclude_set = exclude_arxiv_ids or set()
        ranked_indices: list[int] = []

        for index, score in enumerate(scores):
            if score <= 0:
                continue
            paper_id = self.bm25_index_to_id.get(index)
            if not paper_id:
                continue
            metadata = self.paper_metadata.get(paper_id, {})
            arxiv_id = metadata.get("arxiv_id", paper_id)
            if arxiv_id in exclude_set:
                continue
            paper_date = str(metadata.get("date", "") or "")
            if before_date and paper_date and paper_date[:7] > before_date[:7]:
                continue
            ranked_indices.append(index)

        ranked_indices.sort(key=lambda item: scores[item], reverse=True)
        rank_dict = self._build_rank_dict(ranked_indices, gt_arxiv_ids or set()) if debug else {}
        results = [
            (self.bm25_index_to_id[index], float(scores[index]), self.paper_metadata[self.bm25_index_to_id[index]])
            for index in ranked_indices[offset : offset + top_k]
        ]
        return results, rank_dict

    def search_citations_vector(self, *args: Any, **kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
        """官方 vector 接口占位。

        参数:
            *args: 未使用。
            **kwargs: 未使用。
        返回值:
            不返回；当前 runner 只支持 BM25。
        """

        del args, kwargs
        raise NotImplementedError("当前 runner 只启用官方 BM25 sparse retrieval")

    def search_citations_hybrid(self, *args: Any, **kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
        """官方 hybrid 接口占位。

        参数:
            *args: 未使用。
            **kwargs: 未使用。
        返回值:
            不返回；当前 runner 只支持 BM25。
        """

        del args, kwargs
        raise NotImplementedError("当前 runner 只启用官方 BM25 sparse retrieval")

    def get_available_search_methods(self) -> list[str]:
        """返回可用检索方式。

        参数:
            无。
        返回值:
            已加载索引时返回 `["bm25"]`。
        """

        return ["bm25"] if self.bm25_index is not None else []

    def _build_rank_dict(self, ranked_indices: list[int], gt_arxiv_ids: set[str]) -> dict[str, dict[str, int]]:
        """构造官方 Avg.Distance 所需 rank_dict。

        参数:
            ranked_indices: 按分数排序后的 BM25 索引下标。
            gt_arxiv_ids: ground truth arXiv ID。
        返回值:
            `arxiv_id -> {rank, total}` 的映射。
        """

        total_rank = max(len(ranked_indices) - 1, 0)
        found: set[str] = set()
        rank_dict: dict[str, dict[str, int]] = {}
        for rank, index in enumerate(ranked_indices):
            paper_id = self.bm25_index_to_id.get(index)
            metadata = self.paper_metadata.get(paper_id or "", {})
            arxiv_id = metadata.get("arxiv_id", paper_id)
            if arxiv_id in gt_arxiv_ids:
                found.add(arxiv_id)
                rank_dict[arxiv_id] = {"rank": rank, "total": total_rank}
        for arxiv_id in gt_arxiv_ids - found:
            rank_dict[arxiv_id] = {"rank": 570205, "total": total_rank}
        return rank_dict

    @staticmethod
    def _normalize_metadata(arxiv_id: str, paper: dict[str, Any]) -> dict[str, Any]:
        """把本地 paper_db 字段转为官方 metadata。

        参数:
            arxiv_id: paper database key。
            paper: 本地论文元数据。
        返回值:
            官方 search tool 需要的 metadata。
        """

        return {
            "title": paper.get("title", ""),
            "authors": paper.get("authors", []),
            "date": paper.get("date", paper.get("published", "")),
            "url": paper.get("url", ""),
            "abstract": paper.get("abstract", ""),
            "arxiv_id": paper.get("arxiv_id", arxiv_id),
        }


def import_official_modules() -> tuple[Any, Any, Any, Any, Any, Any]:
    """导入官方 ScholarGym 模块，并用本地 BM25 shim 替换官方 rag 依赖。

    参数:
        无。
    返回值:
        `(official_eval, official_config, official_api, planner_module, selector_module, utils_module)`。
    """

    if not OFFICIAL_CODE_DIR.exists():
        raise FileNotFoundError(f"找不到官方 ScholarGym code: {OFFICIAL_CODE_DIR}")

    sys.path.insert(0, str(OFFICIAL_CODE_DIR))

    logger_module = types.ModuleType("logger")

    def get_logger(name: str, level: int = logging.INFO, log_file: Optional[str] = None) -> logging.Logger:
        """提供兼容官方 `logger.get_logger` 的轻量 logger。

        参数:
            name: logger 名称。
            level: 日志等级。
            log_file: 可选日志文件路径。
        返回值:
            logging.Logger 实例。
        """

        current_logger = logging.getLogger(name.split(".")[0])
        current_logger.setLevel(level)
        if not current_logger.handlers:
            current_logger.addHandler(logging.StreamHandler(sys.stdout))
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            current_logger.addHandler(logging.FileHandler(log_file))
        return current_logger

    logger_module.get_logger = get_logger
    sys.modules["logger"] = logger_module

    if "bs4" not in sys.modules:
        bs4_module = types.ModuleType("bs4")

        class BeautifulSoup:
            """Browser disabled 时的 bs4 占位类。

            参数:
                *args: 未使用。
                **kwargs: 未使用。
            返回值:
                不返回；如真的触发浏览则抛错，避免静默错误。
            """

            def __init__(self, *args: Any, **kwargs: Any):
                del args, kwargs
                raise RuntimeError("BROWSER_MODE=NONE 时不应调用 BeautifulSoup")

        bs4_module.BeautifulSoup = BeautifulSoup
        sys.modules["bs4"] = bs4_module

    rag_module = types.ModuleType("rag")
    rag_module.CitationRAGSystem = LocalBM25CitationRAGSystem
    sys.modules["rag"] = rag_module

    official_config = importlib.import_module("config")
    official_api = importlib.import_module("api")
    planner_module = importlib.import_module("agent.planner")
    selector_module = importlib.import_module("agent.selector")
    official_eval = importlib.import_module("eval")
    utils_module = importlib.import_module("utils")
    return official_eval, official_config, official_api, planner_module, selector_module, utils_module


def build_paths() -> LocalPaths:
    """构造默认本地路径。

    参数:
        无。
    返回值:
        LocalPaths 实例。
    """

    return LocalPaths(
        paper_db=PROJECT_ROOT / "data/raw/scholargym-full/scholargym_paper_db.json",
        benchmark=PROJECT_ROOT / "data/raw/scholargym-full/scholargym_bench.jsonl",
        bm25=LOCAL_EVAL_DIR / "data/bm25_index.pkl",
        output_base=LOCAL_EVAL_DIR / "results",
        log_dir=LOCAL_EVAL_DIR / "logs",
    )


def configure_official_config(official_config: Any, paths: LocalPaths, args: argparse.Namespace) -> None:
    """把当前项目配置写入官方 config 模块。

    参数:
        official_config: 官方 config 模块。
        paths: 本地路径集合。
        args: 命令行参数。
    返回值:
        无。
    """

    official_config.PAPER_DB_PATH = str(paths.paper_db)
    official_config.BENCHMARK_PATH = str(paths.benchmark)
    official_config.BM25_PATH = str(paths.bm25)
    official_config.FAISS_PATH_PREFIX = str(LOCAL_EVAL_DIR / "data/faiss_index")
    official_config.EVAL_BASE_DIR = str(paths.output_base)
    official_config.DEFAULT_SEARCH_METHOD = "bm25"
    official_config.EVAL_SEARCH_METHOD = "bm25"
    official_config.EVAL_WORKFLOW = "deep_research"
    official_config.LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "glm-5.1")
    official_config.IS_LOCAL_LLM = False
    official_config.LLM_GEN_PARAMS = {
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0")),
        "top_p": float(os.getenv("LLM_TOP_P", "1")),
        "stream": False,
    }
    official_config.EVAL_MAX_ITERATIONS = args.max_iterations
    official_config.MAX_RESULTS_PER_QUERY = args.results_per_query
    official_config.MAX_PAGES_PER_QUERY = args.max_pages_per_query
    official_config.BROWSER_MODE = "NONE"
    official_config.ENABLE_SUMMARIZATION = False
    official_config.ENABLE_REASONING = False
    official_config.ENABLE_STRUCTURED_OUTPUT = False
    official_config.ENABLE_LLM_FILTERING = not args.disable_llm_filtering
    official_config.SAVE_AGENT_TRACES = args.save_agent_traces
    official_config.DEBUG = args.debug
    official_config.TOTAL_PAPER_NUM = 570205


def patch_skill_condition(condition: str, official_api: Any, planner_module: Any, selector_module: Any) -> None:
    """给官方 planner/selector 的 LLM 调用注入 academic-search skill。

    参数:
        condition: `no_skill` 或 `with_skill`。
        official_api: 官方 api 模块。
        planner_module: 官方 planner 模块。
        selector_module: 官方 selector 模块。
    返回值:
        无。
    """

    if condition != "with_skill":
        return

    skill_context = """你正在运行 academic-search skill 的离线 ScholarGym 版本。
核心 workflow: 多轮 query 改写；用前驱/后续/方法演化表达近似引用扩展；
只保留标题和摘要能支撑强相关的论文；不能联网 fetch 或编造 arxiv ID。
"""
    original_sync = official_api._call_llm
    original_async = official_api._call_llm_async

    def wrapped_sync(prompt: str, *args: Any, **kwargs: Any) -> Any:
        return original_sync(f"{skill_context}\n\n{prompt}", *args, **kwargs)

    async def wrapped_async(prompt: str, *args: Any, **kwargs: Any) -> Any:
        return await original_async(f"{skill_context}\n\n{prompt}", *args, **kwargs)

    official_api._call_llm = wrapped_sync
    official_api._call_llm_async = wrapped_async
    planner_module._call_llm = wrapped_sync
    selector_module._call_llm_async = wrapped_async


def patch_selector_return_shape(selector_module: Any) -> None:
    """修复官方 selector 在关闭 LLM filtering 时的返回值形状。

    参数:
        selector_module: 官方 selector 模块。
    返回值:
        无。
    """

    original_decide = selector_module.Selector.decide_for_subquery

    async def wrapped_decide(self: Any, *args: Any, **kwargs: Any) -> tuple[Any, str, dict[str, Any]]:
        result = await original_decide(self, *args, **kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            selected, overview = result
            return selected, overview, {}
        return result

    selector_module.Selector.decide_for_subquery = wrapped_decide


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    """读取 benchmark JSONL。

    参数:
        path: JSONL 文件路径。
    返回值:
        query 记录列表。
    """

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_gt_count(item: dict[str, Any]) -> int:
    """统计 query 的正例 ground truth 数量。

    参数:
        item: ScholarGym query 记录。
    返回值:
        正例论文数。
    """

    papers = item.get("cited_paper", [])
    labels = item.get("gt_label", [])
    if labels and len(labels) == len(papers):
        return sum(1 for paper, label in zip(papers, labels) if label == 1 and paper.get("arxiv_id"))
    return sum(1 for paper in papers if paper.get("arxiv_id"))


def select_queries(queries: list[dict[str, Any]], args: argparse.Namespace) -> list[tuple[int, dict[str, Any]]]:
    """按 subset 和数量参数选择 query。

    参数:
        queries: 全量 query。
        args: 命令行参数。
    返回值:
        `(原始下标, query)` 列表，原始下标用于官方 checkpoint。
    """

    indexed = list(enumerate(queries))
    if args.subset == "test_fast":
        logger.warning("本地 benchmark 没有官方 split 字段；test_fast 暂按发布文件前 200 条近似。")
        indexed = indexed[:200]
    elif args.subset == "test_hard":
        logger.warning("本地 benchmark 没有官方 hard 标记；test_hard 暂按 GT 数量最多的 100 条近似。")
        indexed = sorted(indexed, key=lambda pair: extract_gt_count(pair[1]), reverse=True)[:100]

    if args.start_index:
        indexed = indexed[args.start_index :]
    if args.max_queries is not None:
        indexed = indexed[: args.max_queries]
    return indexed


def aggregate_summary(results: list[dict[str, Any]], total_queries: int, args: argparse.Namespace, official_config: Any) -> dict[str, Any]:
    """聚合官方 detailed_results 为 summary。

    参数:
        results: 单 query 官方结果列表。
        total_queries: 本次计划评估总条数。
        args: 命令行参数。
        official_config: 官方 config 模块。
    返回值:
        summary 指标字典。
    """

    valid = [item for item in results if item.get("iteration_results")]
    final_rows = [item["iteration_results"][-1] for item in valid]
    summary: dict[str, Any] = {
        "model": official_config.LLM_MODEL_NAME,
        "condition": args.condition,
        "workflow": "official_deep_research",
        "search_method": "bm25",
        "llm_filtering": official_config.ENABLE_LLM_FILTERING,
        "max_iterations": args.max_iterations,
        "results_per_query": args.results_per_query,
        "max_pages_per_query": args.max_pages_per_query,
        "total_queries": total_queries,
        "successful_queries": len(valid),
        "avg_recall": mean(row["recall"] for row in final_rows) if final_rows else 0.0,
        "avg_precision": mean(row["precision"] for row in final_rows) if final_rows else 0.0,
        "avg_retrieval_recall": mean(row["retrieval_recall"] for row in final_rows) if final_rows else 0.0,
        "avg_retrieval_precision": mean(row["retrieval_precision"] for row in final_rows) if final_rows else 0.0,
        "timestamp": datetime.now().isoformat(),
    }
    
    for iteration in range(1, args.max_iterations + 1):
        rows = [
            item["iteration_results"][iteration - 1]
            for item in valid
            if len(item.get("iteration_results", [])) >= iteration
        ]
        if not rows:
            continue
        summary[f"avg_recall_iter_{iteration}"] = mean(row["recall"] for row in rows)
        summary[f"avg_precision_iter_{iteration}"] = mean(row["precision"] for row in rows)
        summary[f"avg_retrieval_recall_iter_{iteration}"] = mean(row["retrieval_recall"] for row in rows)
        summary[f"avg_retrieval_precision_iter_{iteration}"] = mean(row["retrieval_precision"] for row in rows)
        summary[f"avg_distance_iter_{iteration}"] = mean(row.get("avg_distance", 0.0) for row in rows)
        summary[f"avg_discarded_ratio_iter_{iteration}"] = mean(
            row.get("iteration_metrics", {}).get("discarded_ratio", 0.0) for row in rows
        )
        summary[f"avg_total_during_iter_{iteration}"] = mean(row.get("total_during", 0.0) for row in rows)
    return summary


def write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    """原子化写入 summary.json。

    参数:
        output_dir: 输出目录。
        summary: 聚合指标。
    返回值:
        无。
    """

    tmp_path = output_dir / "summary.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    tmp_path.replace(output_dir / "summary.json")


def parse_args() -> argparse.Namespace:
    """解析 CLI 参数。

    参数:
        无。
    返回值:
        argparse.Namespace。
    """

    parser = argparse.ArgumentParser(description="ScholarGym official-code runner")
    parser.add_argument("--subset", choices=["all", "test_fast", "test_hard"], default="test_fast")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--condition", choices=["no_skill", "with_skill"], default="no_skill")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--results-per-query", type=int, default=10)
    parser.add_argument("--max-pages-per-query", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--query-retries", type=int, default=6)
    parser.add_argument("--retry-sleep", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--disable-llm-filtering", action="store_true")
    parser.add_argument("--save-agent-traces", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--test-api", action="store_true")
    return parser.parse_args()


def run() -> None:
    """运行官方 ScholarGym 评估。

    参数:
        无。
    返回值:
        无。
    """

    args = parse_args()
    paths = build_paths()
    paths.log_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        logger.info("启用 smoke test：2 条、1 iteration、2 results/query、关闭 selector LLM。")
        args.max_queries = args.max_queries or 2
        args.max_iterations = 1
        args.results_per_query = 2
        args.max_pages_per_query = 1
        args.disable_llm_filtering = True
        args.save_every = 1

    official_eval, official_config, official_api, planner_module, selector_module, utils_module = import_official_modules()
    configure_official_config(official_config, paths, args)
    patch_selector_return_shape(selector_module)
    patch_skill_condition(args.condition, official_api, planner_module, selector_module)

    if args.test_api:
        response = official_api._call_llm("只回答 pong", official_config.LLM_MODEL_NAME, official_config.LLM_GEN_PARAMS, False)
        logger.info("API 测试响应: %s", str(response)[:200])
        return
    
    for required_path in [paths.paper_db, paths.benchmark, paths.bm25]:
        if not required_path.exists():
            raise FileNotFoundError(f"缺少必要文件: {required_path}")

    queries = load_benchmark(paths.benchmark)
    indexed_queries = select_queries(queries, args)
    if not indexed_queries:
        raise ValueError("没有待评估 query")

    output_dir = Path(args.output) if args.output else (
        paths.output_base
        / f"{official_config.LLM_MODEL_NAME}_{args.condition}_{args.subset}_{args.max_queries or 'all'}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    official_config.CASE_STUDY_OUTPUT_DIR = str(output_dir / "case_study")

    with (output_dir / "official_config_effective.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "paper_db": official_config.PAPER_DB_PATH,
                "benchmark": official_config.BENCHMARK_PATH,
                "bm25": official_config.BM25_PATH,
                "model": official_config.LLM_MODEL_NAME,
                "condition": args.condition,
                "search_method": official_config.EVAL_SEARCH_METHOD,
                "max_iterations": official_config.EVAL_MAX_ITERATIONS,
                "results_per_query": official_config.MAX_RESULTS_PER_QUERY,
                "max_pages_per_query": official_config.MAX_PAGES_PER_QUERY,
                "llm_filtering": official_config.ENABLE_LLM_FILTERING,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    rag_system = LocalBM25CitationRAGSystem(search_method="bm25")
    rag_system.load_or_build_indices(str(paths.paper_db), "", str(paths.bm25), rebuild=False)
    evaluator = official_eval.CitationEvaluator(
        rag_system=rag_system,
        llm_model=official_config.LLM_MODEL_NAME,
        is_local=False,
        prompt_type=official_config.EVAL_PROMPT_TYPE,
        search_method="bm25",
        trace_recorder=None,
    )

    results_file = output_dir / "results.jsonl"
    checkpoint = utils_module.CheckpointManager(str(results_file))
    if args.resume:
        checkpoint.load_checkpoint()
    elif results_file.exists():
        results_file.unlink()

    selected_total = len(indexed_queries)
    pending = [(idx, item) for idx, item in indexed_queries if not checkpoint.is_processed(idx)]
    logger.info("准备评估 %s 条；已完成 %s 条；待跑 %s 条", selected_total, len(checkpoint.cached_results), len(pending))

    def run_one(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        """运行单条 query。

        参数:
            pair: `(原始下标, query_item)`。
        返回值:
            官方单条结果；失败时返回 error 字段。
        """

        idx, query_item = pair
        last_error = ""
        for attempt in range(1, args.query_retries + 1):
            try:
                result = evaluator.evaluate_single_query_deep_research(
                    query_item,
                    results_per_query=official_config.MAX_RESULTS_PER_QUERY,
                    max_iterations=official_config.EVAL_MAX_ITERATIONS,
                    idx=idx,
                )
                if result is None:
                    return {"idx": idx, "qid": query_item.get("qid", ""), "error": "official_workflow_returned_none"}
                result["qid"] = query_item.get("qid", "")
                result["source"] = query_item.get("source", "")
                return result
            except Exception as error:
                last_error = str(error)
                logger.exception("Query %s attempt %s/%s failed", idx, attempt, args.query_retries)
                if attempt < args.query_retries:
                    time.sleep(args.retry_sleep)

        return {
            "idx": idx,
            "qid": query_item.get("qid", ""),
            "source": query_item.get("source", ""),
            "error": f"failed_after_retries: {last_error}",
        }

    completed_this_run = 0
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_one, pair): pair for pair in pending}
            for future in tqdm(as_completed(futures), total=len(pending), desc="官方评估进度"):
                checkpoint.append_result(future.result())
                completed_this_run += 1
                if completed_this_run % args.save_every == 0:
                    write_summary(output_dir, aggregate_summary(checkpoint.cached_results, selected_total, args, official_config))
    else:
        for pair in tqdm(pending, desc="官方评估进度"):
            checkpoint.append_result(run_one(pair))
            completed_this_run += 1
            if completed_this_run % args.save_every == 0:
                write_summary(output_dir, aggregate_summary(checkpoint.cached_results, selected_total, args, official_config))

    summary = aggregate_summary(checkpoint.cached_results, selected_total, args, official_config)
    write_summary(output_dir, summary)
    shutil.copyfile(results_file, output_dir / "detailed_results.jsonl")
    logger.info("完成。结果目录: %s", output_dir)
    logger.info(
        "Recall %.4f | Precision %.4f | Ret.R %.4f",
        summary.get("avg_recall", 0.0),
        summary.get("avg_precision", 0.0),
        summary.get("avg_retrieval_recall", 0.0),
    )


if __name__ == "__main__":
    run()
