"""AutoResearchBench 测评主脚本。

评估 LLM 的"谜语式"深度学术搜索能力。给定一个复杂的论文描述，
需要推理出具体是哪篇论文并给出 arxiv_id。

运行方式:
    python run_eval.py --max-queries 10 --workers 4

参数:
    --max-queries: 最多评估多少条 query
    --max-iterations: 每条 query 最多迭代次数
    --workers: 并发线程数 (API 最多支持 4)
    --condition: 测评条件，no_skill 为基础版本，with_skill 为注入 academic-search workflow 的版本
    --output: 结果输出目录
"""

import argparse
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from tqdm import tqdm

# 先导入本地 config
import config

# 添加父目录以复用 scholargym 的 api.py
sys.path.insert(0, str(Path(__file__).parent.parent / "scholargym"))
from api import call_llm, test_api_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(config.LOG_DIR) / f"eval_{datetime.now():%Y%m%d_%H%M%S}.log")
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# Prompts
# =============================================================================

SOLVER_PROMPT = """你是一个学术论文搜索专家。给定以下关于某篇论文的描述（可能是谜语式的），
请推理出这篇论文是什么，并给出它的 arXiv ID。

论文描述：
{question}

请仔细分析描述中的线索：
1. 技术细节（算法、架构、数值等）
2. 作者/机构信息
3. 实验设置和结果
4. 时间线索

请用 JSON 格式回答：
```json
{{
    "reasoning": "你的推理过程",
    "paper_title": "论文标题（如果能确定）",
    "arxiv_id": "arXiv ID，格式如 2008.07792"
}}
```"""

REFINE_PROMPT = """你之前的回答是错误的。请重新思考这个问题。

论文描述：
{question}

你之前的回答：
- 推理: {prev_reasoning}
- 给出的 arxiv_id: {prev_arxiv_id}

请更仔细地分析线索，给出新的答案：
```json
{{
    "reasoning": "新的推理过程",
    "paper_title": "论文标题",
    "arxiv_id": "正确的 arXiv ID"
}}
```"""


ACADEMIC_SEARCH_SKILL_CONTEXT = """你正在运行 academic-search skill 的离线 benchmark 版本。

核心 workflow:
1. 收集 seed paper: 从描述中抽取技术术语、方法名、实验设置、作者/机构和时间线索。
2. 双向引用扩展: 用“前驱工作 / 后续工作 / 方法演化 / 引用关系”思路缩小候选论文。
3. 验证优先: arxiv ID 必须和论文标题、作者、任务线索匹配；不要只因为 ID 格式合理就输出。
4. 输出约束: 本 benchmark 不能联网 fetch，只能依赖模型内部知识和题面线索；不确定时仍给出最可能答案，但 reasoning 里说明关键依据。
"""


def build_conditioned_prompt(prompt: str, condition: str) -> str:
    """根据测评条件构造最终提示词。

    参数:
        prompt: 原始基础提示词。
        condition: 测评条件，no_skill 表示不注入 skill，with_skill 表示注入 academic-search workflow。
    返回:
        注入条件后的提示词。
    """
    if condition == "with_skill":
        return f"{ACADEMIC_SEARCH_SKILL_CONTEXT}\n\n{prompt}"
    return prompt


# =============================================================================
# 数据加载
# =============================================================================

def load_benchmark(path: str) -> List[Dict[str, Any]]:
    """加载 AutoResearchBench 数据。

    参数:
        path: JSONL 文件路径
    返回:
        query 列表
    """
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


# =============================================================================
# 核心推理
# =============================================================================

def extract_arxiv_id(text: str) -> Optional[str]:
    """从文本中提取 arxiv_id。

    参数:
        text: LLM 回复文本
    返回:
        提取的 arxiv_id 或 None
    """
    # 尝试解析 JSON
    try:
        if "```json" in text:
            json_str = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            json_str = text.split("```")[1].split("```")[0]
        else:
            json_str = text
        
        data = json.loads(json_str.strip())
        arxiv_id = data.get("arxiv_id", "")
        if arxiv_id:
            # 清理格式
            arxiv_id = arxiv_id.replace("arXiv:", "").replace("arxiv:", "").strip()
            return arxiv_id
    except:
        pass
    
    # 正则提取
    patterns = [
        r"arxiv[:\s]*([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)",
        r"([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    
    return None


def solve_query(
    question: str,
    max_iterations: int = 3,
    condition: str = "no_skill",
) -> Tuple[Optional[str], str, int]:
    """解决单个谜语式问题。

    参数:
        question: 问题描述
        max_iterations: 最大迭代次数
        condition: 测评条件，控制是否注入 academic-search skill workflow
    返回:
        (预测的 arxiv_id, 推理过程, 使用的迭代次数)
    """
    prompt = build_conditioned_prompt(SOLVER_PROMPT.format(question=question), condition)
    
    try:
        response = call_llm(prompt, config.LLM_MODEL_NAME, config.LLM_GEN_PARAMS)
        arxiv_id = extract_arxiv_id(response)
        return arxiv_id, response, 1
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        return None, str(e), 1


def run_single_query(
    query_item: Dict[str, Any],
    max_iterations: int = 3,
    condition: str = "no_skill",
) -> Dict[str, Any]:
    """运行单条 query 的评估。

    参数:
        query_item: benchmark 中的一条 query
        max_iterations: 最大迭代次数
        condition: 测评条件，控制是否注入 academic-search skill workflow
    返回:
        评估结果
    """
    question = query_item["question"]
    gt_arxiv_ids = query_item.get("arxiv_id", [])
    gt_answers = query_item.get("answer", [])
    
    # 标准化 ground truth
    if isinstance(gt_arxiv_ids, str):
        gt_arxiv_ids = [gt_arxiv_ids]
    gt_set = set(aid.replace("arXiv:", "").strip() for aid in gt_arxiv_ids)
    
    # 解题
    pred_arxiv_id, reasoning, iterations = solve_query(question, max_iterations, condition)
    
    # 判断正确性
    correct = False
    if pred_arxiv_id:
        pred_clean = pred_arxiv_id.replace("arXiv:", "").strip()
        # 去除版本号比较
        pred_base = pred_clean.split("v")[0]
        for gt in gt_set:
            gt_base = gt.split("v")[0]
            if pred_base == gt_base:
                correct = True
                break
    
    return {
        "question": question[:200] + "...",
        "gt_arxiv_id": list(gt_set),
        "gt_answer": gt_answers,
        "pred_arxiv_id": pred_arxiv_id,
        "correct": correct,
        "iterations": iterations,
        "condition": condition,
        "reasoning": reasoning[:500] + "..." if len(reasoning) > 500 else reasoning,
    }


# =============================================================================
# 评估
# =============================================================================

def run_evaluation(
    queries: List[Dict[str, Any]],
    max_iterations: int = 3,
    output_dir: str = None,
    workers: int = 1,
    condition: str = "no_skill",
) -> Dict[str, Any]:
    """运行完整评估。

    参数:
        queries: query 列表
        max_iterations: 每条 query 最大迭代次数
        output_dir: 结果输出目录
        workers: 并发线程数
        condition: 测评条件，控制是否注入 academic-search skill workflow
    返回:
        汇总指标
    """
    results = []
    
    def process_query(query_item):
        try:
            return run_single_query(query_item, max_iterations, condition)
        except Exception as e:
            logger.error(f"Query 评估失败: {e}")
            return {"error": str(e), "correct": False}
    
    if workers > 1:
        logger.info(f"使用 {workers} 线程并发评估")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_query, q): q for q in queries}
            for future in tqdm(as_completed(futures), total=len(queries), desc="评估进度"):
                results.append(future.result())
    else:
        for query_item in tqdm(queries, desc="评估进度"):
            results.append(process_query(query_item))
    
    # 计算指标
    valid_results = [r for r in results if "correct" in r]
    correct_count = sum(1 for r in valid_results if r["correct"])
    
    accuracy = correct_count / len(valid_results) if valid_results else 0
    
    summary = {
        "model": config.LLM_MODEL_NAME,
        "condition": condition,
        "total_queries": len(queries),
        "successful_queries": len(valid_results),
        "correct_count": correct_count,
        "accuracy": accuracy,
        "timestamp": datetime.now().isoformat(),
    }
    
    # 保存结果
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / "results.jsonl", "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        
        with open(output_path / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"结果已保存: {output_path}")
    
    return summary


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="AutoResearchBench 测评")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1, help="并发线程数 (API 最多支持 4)")
    parser.add_argument("--condition", choices=["no_skill", "with_skill"], default="no_skill")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--test-api", action="store_true", help="只测试 API 连接")
    return parser.parse_args()


def main():
    """主函数。"""
    args = parse_args()
    
    # 确保日志目录存在
    Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
    
    # 测试 API 连接
    if args.test_api:
        logger.info("测试 API 连接...")
        if test_api_connection(config.LLM_MODEL_NAME):
            logger.info("API 连接成功！")
        else:
            logger.error("API 连接失败！")
        return
    
    # 加载数据
    logger.info("加载数据...")
    queries = load_benchmark(config.BENCHMARK_PATH)
    logger.info(f"加载 {len(queries)} 条 queries")
    
    if args.max_queries:
        queries = queries[:args.max_queries]
        logger.info(f"将评估 {len(queries)} 条 queries")
    
    # 确定输出目录
    output_dir = args.output or str(
        Path(config.EVAL_BASE_DIR) / f"{config.LLM_MODEL_NAME}_{args.condition}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    
    # 运行评估
    logger.info("开始评估...")
    summary = run_evaluation(
        queries,
        max_iterations=args.max_iterations,
        output_dir=output_dir,
        workers=args.workers,
        condition=args.condition,
    )
    
    # 打印结果
    logger.info("=" * 50)
    logger.info(f"评估完成！模型: {summary['model']}")
    logger.info(f"Condition: {summary['condition']}")
    logger.info(f"准确率: {summary['accuracy']:.2%} ({summary['correct_count']}/{summary['successful_queries']})")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
