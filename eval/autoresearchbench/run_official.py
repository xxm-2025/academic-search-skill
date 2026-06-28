"""AutoResearchBench 官方工具环境启动器。

本脚本直接复用 `data/raw/autoresearchbench-code/` 的官方实现：
`inference.AgentService`、`tool_deepxivsearch.DeepXivSearchEngine`、
`tool_websearch.WebSearchEngine` 和 `evaluate/*`。这里不重写 agent 或工具逻辑，
只做本地适配：加载 GLM/Zhipu 环境变量、注入缺失的轻量可选依赖 shim、切分
deep/wide 数据、逐条 append 输出、resume、周期性写 summary，以及可选的
academic-search skill A/B prompt 注入。

运行时 pwd 按项目根目录设计，例如：
`python3 eval/autoresearchbench/run_official.py --task deep --max-queries 10 --search-tool deepxiv`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import types
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from dotenv import load_dotenv
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_EVAL_DIR = Path(__file__).resolve().parent
OFFICIAL_CODE_DIR = PROJECT_ROOT / "data/raw/autoresearchbench-code"
DEFAULT_INPUT = PROJECT_ROOT / "data/raw/autoresearchbench/AutoResearchBench.jsonl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def install_optional_dependency_shims() -> None:
    """安装官方代码可选依赖的轻量 shim。

    参数:
        无。
    返回值:
        无。
    """

    if "qwen_agent" not in sys.modules:
        qwen_agent = types.ModuleType("qwen_agent")
        tools_module = types.ModuleType("qwen_agent.tools")
        base_module = types.ModuleType("qwen_agent.tools.base")

        class BaseTool:
            """兼容官方 tool class 继承的占位基类。

            参数:
                无。
            返回值:
                BaseTool 实例。
            """

            name = ""
            description = ""
            parameters: list[dict[str, Any]] = []

        def register_tool(name: str) -> Any:
            """兼容 qwen_agent 的 register_tool 装饰器。

            参数:
                name: 工具名称。
            返回值:
                原样返回 class 的装饰器。
            """

            def decorator(cls: Any) -> Any:
                cls.name = getattr(cls, "name", name)
                return cls

            return decorator

        base_module.BaseTool = BaseTool
        base_module.register_tool = register_tool
        qwen_agent.tools = tools_module
        tools_module.base = base_module
        sys.modules["qwen_agent"] = qwen_agent
        sys.modules["qwen_agent.tools"] = tools_module
        sys.modules["qwen_agent.tools.base"] = base_module

    try:
        import tiktoken  # noqa: F401
    except ImportError:
        tiktoken_module = types.ModuleType("tiktoken")

        class SimpleEncoding:
            """缺少 tiktoken 时的粗略 token counter。

            参数:
                无。
            返回值:
                SimpleEncoding 实例。
            """

            def encode(self, text: str) -> list[str]:
                """粗略把文本切成字符 token。

                参数:
                    text: 输入文本。
                返回值:
                    字符列表。
                """

                return list(text or "")

        def get_encoding(name: str) -> SimpleEncoding:
            """返回粗略 encoding。

            参数:
                name: encoding 名称，未使用。
            返回值:
                SimpleEncoding 实例。
            """

            del name
            return SimpleEncoding()

        def encoding_for_model(model: str) -> SimpleEncoding:
            """返回粗略 model encoding。

            参数:
                model: 模型名，未使用。
            返回值:
                SimpleEncoding 实例。
            """

            del model
            return SimpleEncoding()

        tiktoken_module.get_encoding = get_encoding
        tiktoken_module.encoding_for_model = encoding_for_model
        sys.modules["tiktoken"] = tiktoken_module


def load_env() -> None:
    """加载本地和官方 `.env`，并把 Zhipu 配置映射到官方 OpenAI-compatible 字段。

    参数:
        无。
    返回值:
        无。
    """

    for env_path in [
        LOCAL_EVAL_DIR / ".env",
        PROJECT_ROOT / "eval/scholargym/.env",
        OFFICIAL_CODE_DIR / ".env",
    ]:
        if env_path.exists():
            load_dotenv(env_path, override=False)

    zhipu_key = os.getenv("ZHIPU_API_KEY", "")
    zhipu_base = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    model = os.getenv("LLM_MODEL_NAME", os.getenv("MODEL", "glm-5.1"))

    os.environ.setdefault("MODEL", model)
    os.environ.setdefault("OPENAI_API_KEY", zhipu_key)
    os.environ.setdefault("OPENAI_API_BASE", zhipu_base)
    os.environ.setdefault("PAPER_SEARCH_OPENAI_API_KEY", zhipu_key)
    os.environ.setdefault("PAPER_SEARCH_OPENAI_API_BASE", zhipu_base)
    os.environ.setdefault("PAPER_SEARCH_SUMMARY_MODEL_NAME", model)
    os.environ.setdefault("WEB_SEARCH_OPENAI_API_KEY", zhipu_key)
    os.environ.setdefault("WEB_SEARCH_OPENAI_API_BASE", zhipu_base)
    os.environ.setdefault("WEB_SEARCH_SUMMARY_MODEL_NAME", model)
    os.environ.setdefault("EVAL_OPENAI_API_KEY", zhipu_key)
    os.environ.setdefault("EVAL_OPENAI_API_BASE", zhipu_base)
    os.environ.setdefault("EVAL_MODEL", model)


def import_official_modules() -> tuple[Any, Any, Any, Any, Any]:
    """导入 AutoResearchBench 官方模块。

    参数:
        无。
    返回值:
        `(inference, utils, eval_deep, eval_wide, tool_deepxivsearch)`。
    """

    if not OFFICIAL_CODE_DIR.exists():
        raise FileNotFoundError(f"找不到官方 AutoResearchBench code: {OFFICIAL_CODE_DIR}")
    install_optional_dependency_shims()
    sys.path.insert(0, str(OFFICIAL_CODE_DIR))
    sys.path.insert(0, str(OFFICIAL_CODE_DIR / "evaluate"))

    import inference
    import tool_deepxivsearch
    import utils
    from evaluate import evaluate_deep_search, evaluate_wide_search

    return inference, utils, evaluate_deep_search, evaluate_wide_search, tool_deepxivsearch


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件。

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


def select_items(items: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """选择 deep/wide/all 子集并切片。

    参数:
        items: 全量 AutoResearchBench 数据。
        args: 命令行参数。
    返回值:
        待推理样本列表。
    """

    if args.task != "all":
        items = [item for item in items if str(item.get("type", "")).lower() == args.task]
    if args.eval_start:
        items = items[args.eval_start :]
    if args.eval_end is not None:
        items = items[: max(0, args.eval_end - args.eval_start)]
    if args.max_queries is not None:
        items = items[: args.max_queries]
    return items


def load_completed_questions(output_file: Path) -> set[str]:
    """读取已完成 question，用于 resume。

    参数:
        output_file: inference JSONL 输出路径。
    返回值:
        已完成 question 集合。
    """

    if not output_file.exists():
        return set()
    completed: set[str] = set()
    with output_file.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            question = payload.get("input_data", {}).get("question", "")
            if question:
                completed.add(question)
    return completed


def patch_skill_prompt(condition: str, inference_module: Any) -> None:
    """给官方 agent system prompt 注入 academic-search skill。

    参数:
        condition: no_skill 或 with_skill。
        inference_module: 官方 inference 模块。
    返回值:
        无。
    """

    if condition != "with_skill":
        return
    skill_context = """
You are additionally following the academic-search workflow:
1. Rewrite the query across multiple academic expressions and hidden constraints.
2. Search iteratively; use backward/forward citation-style reasoning when clues mention prior work, follow-up work, or method evolution.
3. Keep only candidates whose title, metadata, TLDR, and retrieved content satisfy the original constraints.
4. Verify arXiv IDs against title/author/task clues before finalizing candidates.
"""
    inference_module.AGENT_SYSTEM_PROMPT = f"{skill_context}\n\n{inference_module.AGENT_SYSTEM_PROMPT}"


def validate_environment(args: argparse.Namespace) -> None:
    """检查官方工具环境必要变量。

    参数:
        args: 命令行参数。
    返回值:
        无；缺失关键变量时抛出 RuntimeError。
    """

    missing: list[str] = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY 或 ZHIPU_API_KEY")
    if not os.getenv("OPENAI_API_BASE"):
        missing.append("OPENAI_API_BASE 或 ZHIPU_BASE_URL")
    if args.search_tool == "deepxiv" and not os.getenv("PAPER_SEARCH_API_URL"):
        missing.append("PAPER_SEARCH_API_URL")
    if args.search_tool == "websearch" and not (os.getenv("JINA_API_KEY") or os.getenv("SERPER_API_KEY")):
        logger.warning("websearch 未配置 JINA_API_KEY/SERPER_API_KEY，Jina 免费端点可能受限或失败。")
    if missing:
        raise RuntimeError("缺少官方工具环境变量: " + ", ".join(missing))


def build_summary(output_file: Path, planned_count: int, args: argparse.Namespace) -> dict[str, Any]:
    """生成推理进度 summary。

    参数:
        output_file: inference JSONL 输出路径。
        planned_count: 本次计划样本数。
        args: 命令行参数。
    返回值:
        summary 字典。
    """

    rows = load_jsonl(output_file) if output_file.exists() else []
    statuses: dict[str, int] = {}
    turn_counts: list[int] = []
    tool_calls: list[int] = []
    for row in rows:
        for result in row.get("inference_results", []):
            status = result.get("status", "unknown")
            statuses[status] = statuses.get(status, 0) + 1
            turn_counts.append(len(result.get("turn_details", [])))
            tool_calls.append(sum(1 for turn in result.get("turn_details", []) if turn.get("action") == "tool"))
    return {
        "model": args.model,
        "condition": args.condition,
        "task": args.task,
        "search_tool": args.search_tool,
        "planned_count": planned_count,
        "completed_records": len(rows),
        "k": args.k,
        "max_turns": args.max_turns,
        "status_counts": statuses,
        "avg_turns": mean(turn_counts) if turn_counts else 0.0,
        "avg_tool_calls": mean(tool_calls) if tool_calls else 0.0,
        "timestamp": datetime.now().isoformat(),
    }


def write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    """写入 summary.json。

    参数:
        output_dir: 输出目录。
        summary: 进度 summary。
    返回值:
        无。
    """

    tmp_path = output_dir / "summary.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    tmp_path.replace(output_dir / "summary.json")


async def run_inference(args: argparse.Namespace) -> Path:
    """复用官方 AgentService 运行推理。

    参数:
        args: 命令行参数。
    返回值:
        inference 输出 JSONL 路径。
    """

    inference_module, utils_module, _, _, _ = import_official_modules()
    patch_skill_prompt(args.condition, inference_module)
    validate_environment(args)

    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir) if args.output_dir else (
        LOCAL_EVAL_DIR
        / "results"
        / f"official_{args.search_tool}_{args.condition}_{args.task}_{args.max_queries or 'all'}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "inference.jsonl"

    items = select_items(load_jsonl(input_file), args)
    completed_questions = load_completed_questions(output_file) if args.resume else set()
    pending_items = [item for item in items if item.get("question") not in completed_questions]
    logger.info("AutoResearchBench 官方推理：计划 %s 条，已完成 %s 条，待跑 %s 条", len(items), len(completed_questions), len(pending_items))

    agent = inference_module.AgentService(
        model=args.model,
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_API_BASE"],
        paper_search_tool=args.search_tool,
        max_turns=args.max_turns,
        verbose=args.verbose,
    )
    semaphore = asyncio.Semaphore(args.workers)

    try:
        with output_file.open("a", encoding="utf-8") as handle:
            tasks = [agent.run_inference_for_file(item, args.k, semaphore) for item in pending_items]
            completed_this_run = 0
            for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="ARB官方推理"):
                result = await future
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                completed_this_run += 1
                if completed_this_run % args.save_every == 0:
                    write_summary(output_dir, build_summary(output_file, len(items), args))
    finally:
        await agent.close()

    write_summary(output_dir, build_summary(output_file, len(items), args))
    logger.info("官方推理完成，输出: %s", output_file)
    return output_file


def run_wide_evaluation(output_file: Path, args: argparse.Namespace) -> None:
    """复用官方 wide evaluator 评估 IoU。

    参数:
        output_file: inference JSONL 输出路径。
        args: 命令行参数。
    返回值:
        无。
    """

    _, _, _, evaluate_wide_search, _ = import_official_modules()
    results = evaluate_wide_search.evaluate_file(str(output_file), use_jina=False, max_records=args.eval_max_records)
    output_path = output_file.parent / "wide_evaluation.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "summary": evaluate_wide_search.build_summary(results),
                "details": results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Wide evaluation 已保存: %s", output_path)


async def run_deep_evaluation(output_file: Path, args: argparse.Namespace) -> None:
    """复用官方 deep evaluator 评估 Accuracy。

    参数:
        output_file: inference JSONL 输出路径。
        args: 命令行参数。
    返回值:
        无。
    """

    _, _, evaluate_deep_search, _, _ = import_official_modules()
    judge = evaluate_deep_search.LLMJudge(
        model_name=args.eval_model or args.model,
        api_key=os.environ["EVAL_OPENAI_API_KEY"],
        api_base=os.environ["EVAL_OPENAI_API_BASE"],
    )
    semaphore = asyncio.Semaphore(args.eval_workers)
    evaluator = evaluate_deep_search.Evaluator(judge, semaphore)
    rows = load_jsonl(output_file)
    if args.eval_max_records is not None:
        rows = rows[: args.eval_max_records]
    try:
        details = [await evaluator.evaluate_item(row) for row in tqdm(rows, desc="Deep官方评估")]
    finally:
        await judge.close()
    output_path = output_file.parent / "deep_evaluation.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "summary": evaluate_deep_search.build_summary(details),
                "details": details,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Deep evaluation 已保存: %s", output_path)


def parse_args() -> argparse.Namespace:
    """解析 CLI 参数。

    参数:
        无。
    返回值:
        argparse.Namespace。
    """

    parser = argparse.ArgumentParser(description="AutoResearchBench official-code runner")
    parser.add_argument("--input-file", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--task", choices=["deep", "wide", "all"], default="deep")
    parser.add_argument("--condition", choices=["no_skill", "with_skill"], default="no_skill")
    parser.add_argument("--search-tool", choices=["deepxiv", "websearch"], default="deepxiv")
    parser.add_argument("--model", default=os.getenv("MODEL", os.getenv("LLM_MODEL_NAME", "glm-5.1")))
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--eval-start", type=int, default=0)
    parser.add_argument("--eval-end", type=int, default=None)
    parser.add_argument("-k", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-eval", action="store_true")
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--eval-model", default=None)
    parser.add_argument("--eval-max-records", type=int, default=None)
    parser.add_argument("--check-env", action="store_true")
    return parser.parse_args()


async def main() -> None:
    """主入口。

    参数:
        无。
    返回值:
        无。
    """

    load_env()
    args = parse_args()
    if args.smoke_test:
        args.max_queries = args.max_queries or 1
        args.max_turns = min(args.max_turns, 2)
        args.workers = 1
        args.save_every = 1

    if args.check_env:
        validate_environment(args)
        logger.info("AutoResearchBench 官方工具环境变量检查通过。")
        return

    output_file = await run_inference(args)
    if args.run_eval:
        if args.task == "wide":
            run_wide_evaluation(output_file, args)
        elif args.task == "deep":
            await run_deep_evaluation(output_file, args)
        else:
            logger.warning("--task all 时请分别对 deep/wide 输出运行评估。")


if __name__ == "__main__":
    asyncio.run(main())
