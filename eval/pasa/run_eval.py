"""PaSa 静态检索 A/B 测评脚本。

本脚本用于评估 GLM-5.1 在 PaSa 查询集上的学术论文搜索能力，并比较是否注入
`academic-search` skill workflow 的差异。它使用 PaSa 发布的
`paper_database/id2paper.json` 构建 title-only BM25 静态检索环境，避免开放搜索的
时间漂移；每条 query 流程为：

1. Planner LLM 生成多条学术搜索子查询；
2. BM25 在 569K PaSa title corpus 上检索候选论文；
3. 可选 Selector LLM 从候选中筛强相关论文；
4. 用 `answer_arxiv_id` 计算 Recall / Precision / F1 / Retrieval Recall。

结果逐条追加到 `results.jsonl`，每 `--save-every` 条重写 `summary.json`，支持
`--resume` 续跑。运行时 pwd 假设为项目根目录。
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from rank_bm25 import BM25Okapi
from tqdm import tqdm

import config

sys.path.insert(0, str(config.PROJECT_ROOT / "eval/scholargym"))
from api import call_llm, test_api_connection  # noqa: E402


Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(config.LOG_DIR) / f"eval_{datetime.now():%Y%m%d_%H%M%S}.log"),
    ],
)
logger = logging.getLogger(__name__)


ACADEMIC_SEARCH_SKILL_CONTEXT = """你正在运行 academic-search skill 的离线 PaSa benchmark 版本。

核心 workflow:
1. 收集 seed paper: 多轮改写 query，覆盖关键术语、方法名、应用场景和可能的论文标题表达。
2. 双向引用扩展: 在静态 title corpus 中，用“前驱工作 / 后续工作 / 引用关系 / 方法演化”等表达近似 backward/forward expansion。
3. 四维筛选: 只选择标题能支撑强相关的论文；不要因为术语相似就选。
4. 输出约束: 本 benchmark 不能联网 fetch，不能编造外部链接或 arxiv ID，只能基于候选论文做判断。
"""


PLANNER_PROMPT = """你是 PaSa academic paper search 的 Planner。给定研究者的文献搜索需求，生成 4-8 个适合在论文标题库中检索的英文子查询。

用户问题:
{question}

要求:
1. 保留原问题中的所有关键约束。
2. 覆盖同义词、方法名、任务名、理论名、可能论文标题表达。
3. 如果问题是在找一组论文，要兼顾 recall；如果是在找特定主题，避免过窄。
4. 每个子查询 4-12 个英文词。

只输出 JSON:
{{
  "subqueries": [
    {{"text": "...", "target_k": 20}},
    {{"text": "...", "target_k": 20}}
  ]
}}"""


SELECTOR_PROMPT = """你是 PaSa paper selector。判断候选论文标题是否满足用户的文献搜索需求。

用户问题:
{question}

候选论文:
{candidates}

要求:
1. selected 只能包含候选列表中的 arxiv_id。
2. 只基于标题判断，不要引入外部知识。
3. 如果标题明显匹配用户需求，保留；如果只是弱关键词重合，丢弃。

只输出 JSON:
{{
  "selected": ["1234.56789", "2345.67890"],
  "overview": "筛选理由概述"
}}"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件。

    参数:
        path: JSONL 文件路径。
    返回值:
        JSON object 列表。
    """

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_bm25(path: Path) -> tuple[BM25Okapi, list[str], list[str]]:
    """加载 PaSa title BM25 索引。

    参数:
        path: pickle 索引路径。
    返回值:
        `(bm25, arxiv_ids, titles)`。
    """

    with path.open("rb") as file:
        data = pickle.load(file)
    return data["bm25"], data["arxiv_ids"], data["titles"]


def parse_json_response(response: str) -> dict[str, Any]:
    """从 LLM 回复中提取 JSON。

    参数:
        response: LLM 原始回复。
    返回值:
        JSON object 字典。
    """

    cleaned = re.sub(r"<think>.*?</think>|<thought>.*?</thought>", "", response, flags=re.DOTALL)
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0]
    else:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)
    return json.loads(cleaned.strip())


def build_prompt(prompt: str, condition: str) -> str:
    """按 A/B 条件构造 prompt。

    参数:
        prompt: 基础 prompt。
        condition: `no_skill` 或 `with_skill`。
    返回值:
        最终 prompt。
    """

    if condition == "with_skill":
        return f"{ACADEMIC_SEARCH_SKILL_CONTEXT}\n\n{prompt}"
    return prompt


def normalize_arxiv_id(arxiv_id: str) -> str:
    """标准化 arxiv ID。

    参数:
        arxiv_id: 原始 arxiv ID。
    返回值:
        去除版本号和前缀后的 ID。
    """

    cleaned = re.sub(r"(?i)arxiv:", "", str(arxiv_id)).strip()
    return cleaned.split("v")[0]


def get_gold_ids(item: dict[str, Any]) -> set[str]:
    """从 PaSa query 中提取 gold arxiv IDs。

    参数:
        item: PaSa query 记录。
    返回值:
        标准化后的 gold arxiv ID 集合。
    """

    return {normalize_arxiv_id(arxiv_id) for arxiv_id in item.get("answer_arxiv_id", []) if arxiv_id}


def normalize_subqueries(raw_items: list[dict[str, Any]], fallback: str, max_subqueries: Optional[int]) -> list[dict[str, Any]]:
    """规范化 planner 输出的子查询。

    参数:
        raw_items: planner 输出列表。
        fallback: planner 失败时使用的原始 query。
        max_subqueries: 最多保留多少个子查询。
    返回值:
        每个元素包含 text 和 target_k。
    """

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        target_k = max(1, min(int(item.get("target_k", 20) or 20), 50))
        normalized.append({"text": text, "target_k": target_k})
    if not normalized:
        normalized = [{"text": fallback, "target_k": 20}]
    return normalized[:max_subqueries] if max_subqueries is not None else normalized


def plan_subqueries(question: str, condition: str, max_subqueries: Optional[int]) -> list[dict[str, Any]]:
    """调用 LLM 规划搜索子查询。

    参数:
        question: PaSa 用户问题。
        condition: `no_skill` 或 `with_skill`。
        max_subqueries: 最多子查询数量。
    返回值:
        子查询列表。
    """

    prompt = build_prompt(PLANNER_PROMPT.format(question=question), condition)
    try:
        response = call_llm(prompt, config.LLM_MODEL_NAME, config.LLM_GEN_PARAMS)
        data = parse_json_response(response)
        return normalize_subqueries(data.get("subqueries", []), question, max_subqueries)
    except Exception as error:
        logger.warning("Planner 失败，回退原始 query: %s", error)
        return [{"text": question, "target_k": 20}]


def search_titles(
    query: str,
    bm25: BM25Okapi,
    arxiv_ids: list[str],
    titles: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    """在 PaSa title BM25 索引中检索。

    参数:
        query: 搜索 query。
        bm25: BM25Okapi 实例。
        arxiv_ids: 下标对齐 arxiv ID。
        titles: 下标对齐标题。
        top_k: 返回数量。
    返回值:
        检索结果列表。
    """

    tokens = re.findall(r"[a-z0-9]+", query.lower())
    scores = bm25.get_scores(tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]
    return [
        {
            "arxiv_id": arxiv_ids[index],
            "title": titles[index],
            "score": float(scores[index]),
            "rank": rank,
        }
        for rank, index in enumerate(ranked_indices, start=1)
        if scores[index] > 0
    ]


def select_papers(question: str, candidates: list[dict[str, Any]], condition: str, selection_mode: str) -> tuple[set[str], str]:
    """选择最终相关论文。

    参数:
        question: PaSa 用户问题。
        candidates: 去重后的候选论文列表。
        condition: `no_skill` 或 `with_skill`。
        selection_mode: `retrieval` 直接全选；`llm` 调 selector。
    返回值:
        `(selected_arxiv_ids, overview)`。
    """

    if selection_mode == "retrieval":
        return {normalize_arxiv_id(item["arxiv_id"]) for item in candidates}, "selection-mode=retrieval"

    candidate_text = "\n".join(
        f"- arxiv_id={item['arxiv_id']} | title={item['title']} | score={item['score']:.4f}"
        for item in candidates[:80]
    )
    prompt = build_prompt(SELECTOR_PROMPT.format(question=question, candidates=candidate_text), condition)
    try:
        response = call_llm(prompt, config.LLM_MODEL_NAME, config.LLM_GEN_PARAMS)
        data = parse_json_response(response)
        selected = {normalize_arxiv_id(arxiv_id) for arxiv_id in data.get("selected", [])}
        candidate_ids = {normalize_arxiv_id(item["arxiv_id"]) for item in candidates}
        return selected & candidate_ids, str(data.get("overview", ""))
    except Exception as error:
        logger.warning("Selector 失败，回退 top-10: %s", error)
        return {normalize_arxiv_id(item["arxiv_id"]) for item in candidates[:10]}, "selector failed; fallback top-10"


def calculate_metrics(gold_ids: set[str], retrieved_ids: set[str], selected_ids: set[str]) -> dict[str, float]:
    """计算检索和选择指标。

    参数:
        gold_ids: 标准答案 arxiv ID 集合。
        retrieved_ids: 检索候选 ID 集合。
        selected_ids: 最终选择 ID 集合。
    返回值:
        指标字典。
    """

    retrieved_hits = gold_ids & retrieved_ids
    selected_hits = gold_ids & selected_ids
    recall = len(selected_hits) / len(gold_ids) if gold_ids else 0.0
    precision = len(selected_hits) / len(selected_ids) if selected_ids else 0.0
    ret_recall = len(retrieved_hits) / len(gold_ids) if gold_ids else 0.0
    ret_precision = len(retrieved_hits) / len(retrieved_ids) if retrieved_ids else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "ret_recall": ret_recall,
        "ret_precision": ret_precision,
        "hit_count": float(len(selected_hits)),
        "retrieval_hit_count": float(len(retrieved_hits)),
    }


def run_single_query(
    item: dict[str, Any],
    bm25: BM25Okapi,
    arxiv_ids: list[str],
    titles: list[str],
    condition: str,
    max_subqueries: Optional[int],
    selection_mode: str,
) -> dict[str, Any]:
    """执行单条 PaSa query。

    参数:
        item: PaSa query 记录。
        bm25: BM25Okapi 实例。
        arxiv_ids: 下标对齐 arxiv ID。
        titles: 下标对齐标题。
        condition: `no_skill` 或 `with_skill`。
        max_subqueries: 最多子查询数。
        selection_mode: `retrieval` 或 `llm`。
    返回值:
        单条评估结果。
    """

    start = time.time()
    question = item["question"]
    gold_ids = get_gold_ids(item)
    subqueries = plan_subqueries(question, condition, max_subqueries)

    candidate_map: dict[str, dict[str, Any]] = {}
    subquery_results: list[dict[str, Any]] = []
    for subquery in subqueries:
        results = search_titles(subquery["text"], bm25, arxiv_ids, titles, subquery["target_k"])
        for result in results:
            normalized_id = normalize_arxiv_id(result["arxiv_id"])
            if normalized_id not in candidate_map or result["score"] > candidate_map[normalized_id]["score"]:
                candidate_map[normalized_id] = result
        subquery_results.append({"subquery": subquery, "results": results})

    candidates = sorted(candidate_map.values(), key=lambda item_: item_["score"], reverse=True)
    retrieved_ids = {normalize_arxiv_id(item_["arxiv_id"]) for item_ in candidates}
    selected_ids, overview = select_papers(question, candidates, condition, selection_mode)
    metrics = calculate_metrics(gold_ids, retrieved_ids, selected_ids)

    return {
        "qid": item.get("qid", ""),
        "question": question,
        "source_meta": item.get("source_meta", {}),
        "gold_arxiv_ids": sorted(gold_ids),
        "gold_titles": item.get("answer", []),
        "condition": condition,
        "selection_mode": selection_mode,
        "subqueries": subqueries,
        "retrieved_count": len(retrieved_ids),
        "selected_count": len(selected_ids),
        "selected_arxiv_ids": sorted(selected_ids),
        "selector_overview": overview,
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "ret_recall": metrics["ret_recall"],
        "ret_precision": metrics["ret_precision"],
        "duration_sec": time.time() - start,
        "subquery_results": subquery_results,
    }


def summarize(results: list[dict[str, Any]], total_queries: int, args: argparse.Namespace) -> dict[str, Any]:
    """聚合结果。

    参数:
        results: 单条评估结果列表。
        total_queries: 本次计划评估总数。
        args: 命令行参数。
    返回值:
        summary 字典。
    """

    valid = [result for result in results if "recall" in result]
    return {
        "model": config.LLM_MODEL_NAME,
        "dataset": args.dataset,
        "condition": args.condition,
        "selection_mode": args.selection_mode,
        "total_queries": total_queries,
        "successful_queries": len(valid),
        "avg_recall": mean([r["recall"] for r in valid]) if valid else 0.0,
        "avg_precision": mean([r["precision"] for r in valid]) if valid else 0.0,
        "avg_f1": mean([r["f1"] for r in valid]) if valid else 0.0,
        "avg_ret_recall": mean([r["ret_recall"] for r in valid]) if valid else 0.0,
        "avg_ret_precision": mean([r["ret_precision"] for r in valid]) if valid else 0.0,
        "avg_duration_sec": mean([r["duration_sec"] for r in valid]) if valid else 0.0,
        "timestamp": datetime.now().isoformat(),
    }


def write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    """写入 summary.json。

    参数:
        output_dir: 输出目录。
        summary: 汇总指标。
    返回值:
        无。
    """

    tmp_path = output_dir / "summary.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    tmp_path.replace(output_dir / "summary.json")


def load_existing_results(path: Path) -> list[dict[str, Any]]:
    """加载已有 results.jsonl。

    参数:
        path: results.jsonl 路径。
    返回值:
        已完成结果列表。
    """

    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """运行 PaSa 批量评估。

    参数:
        args: CLI 参数。
    返回值:
        summary 字典。
    """

    if not config.BM25_PATH.exists():
        raise FileNotFoundError(f"PaSa BM25 index 不存在: {config.BM25_PATH}，请先运行 python3 eval/pasa/build_bm25_index.py")

    data_path = config.AUTOSCHOLAR_TEST_PATH if args.dataset == "autoscholar_test" else config.REALSCHOLAR_TEST_PATH
    queries = load_jsonl(data_path)
    if args.max_queries is not None:
        queries = queries[: args.max_queries]

    bm25, arxiv_ids, titles = load_bm25(config.BM25_PATH)
    output_dir = Path(args.output) if args.output else (
        config.EVAL_BASE_DIR / f"{config.LLM_MODEL_NAME}_{args.condition}_{args.dataset}_{len(queries)}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"

    results = load_existing_results(results_path) if args.resume else []
    completed_qids = {result.get("qid") for result in results}
    pending = [query for query in queries if query.get("qid") not in completed_qids]
    logger.info("PaSa %s: total=%s completed=%s pending=%s", args.dataset, len(queries), len(results), len(pending))

    def process(query_item: dict[str, Any]) -> dict[str, Any]:
        last_error = ""
        for attempt in range(1, args.query_retries + 1):
            try:
                return run_single_query(
                    query_item,
                    bm25,
                    arxiv_ids,
                    titles,
                    args.condition,
                    args.max_subqueries,
                    args.selection_mode,
                )
            except Exception as error:
                last_error = str(error)
                logger.exception("Query %s attempt %s/%s failed", query_item.get("qid", ""), attempt, args.query_retries)
                if attempt < args.query_retries:
                    time.sleep(args.retry_sleep)
        return {"qid": query_item.get("qid", ""), "question": query_item.get("question", ""), "error": last_error}

    completed_this_run = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process, query): query for query in pending}
        for future in tqdm(as_completed(futures), total=len(futures), desc="PaSa评估"):
            result = future.result()
            results.append(result)
            with results_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
            completed_this_run += 1
            if completed_this_run % args.save_every == 0:
                write_summary(output_dir, summarize(results, len(queries), args))

    summary = summarize(results, len(queries), args)
    write_summary(output_dir, summary)
    return summary


def parse_args() -> argparse.Namespace:
    """解析 CLI 参数。

    参数:
        无。
    返回值:
        argparse.Namespace。
    """

    parser = argparse.ArgumentParser(description="PaSa static title-search eval")
    parser.add_argument("--dataset", choices=["autoscholar_test", "realscholar_test"], default="realscholar_test")
    parser.add_argument("--condition", choices=["no_skill", "with_skill"], default="no_skill")
    parser.add_argument("--selection-mode", choices=["retrieval", "llm"], default="llm")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--max-subqueries", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--query-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--test-api", action="store_true")
    return parser.parse_args()


def main() -> None:
    """主入口。

    参数:
        无。
    返回值:
        无。
    """

    args = parse_args()
    if args.test_api:
        print(test_api_connection(config.LLM_MODEL_NAME))
        return
    summary = run_evaluation(args)
    logger.info("PaSa 评估完成: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

