# AutoResearchBench 评估

评估 LLM 的"谜语式"深度学术搜索能力。

## 数据集

- **1000 条**问题：本地数据为 `deep=600`、`wide=400`
- Deep：每个问题是一个复杂的论文描述（谜语），答案是唯一论文或 None
- Wide：每个问题需要找全满足条件的一组论文
- 这是最难的学术搜索 benchmark（SOTA ~9%）

## 官方工具环境

优先使用 `run_official.py`。它复用 `data/raw/autoresearchbench-code/` 的官方
`inference.py`、`tool_deepxivsearch.py`、`tool_websearch.py` 和 `evaluate/*`，
不会走旧版 `run_eval.py` 的 `llm_only` 猜测模式。

先复制配置：

```bash
cp eval/autoresearchbench/.env.example eval/autoresearchbench/.env
```

DeepXiv 官方复刻需要填写：

- `PAPER_SEARCH_API_URL`：官方 DeepXiv retrieval API 地址
- `ZHIPU_API_KEY` 或 `OPENAI_API_KEY`
- `OPENAI_API_BASE=https://open.bigmodel.cn/api/paas/v4`

检查环境：

```bash
python3 eval/autoresearchbench/run_official.py --check-env --search-tool deepxiv
```

Smoke test：

```bash
python3 eval/autoresearchbench/run_official.py --smoke-test --task deep --search-tool deepxiv
```

跑 Deep / Wide：

```bash
python3 eval/autoresearchbench/run_official.py --task deep --max-queries 600 --workers 4 --search-tool deepxiv --resume
python3 eval/autoresearchbench/run_official.py --task wide --max-queries 400 --workers 4 --search-tool deepxiv --resume
```

有 skill / 无 skill A/B：

```bash
python3 eval/autoresearchbench/run_official.py --task deep --condition no_skill --max-queries 600 --workers 4 --search-tool deepxiv --resume
python3 eval/autoresearchbench/run_official.py --task deep --condition with_skill --max-queries 600 --workers 4 --search-tool deepxiv --resume
```

推理结果会逐条追加到 `inference.jsonl`，中断后加 `--resume` 会按 question 跳过已完成样本。

## 旧版 LLM-only 运行

```bash
# 测试 API 连接
python run_eval.py --test-api

# 快速测试 (10 条)
python run_eval.py --max-queries 10

# 4 并发评估 (推荐)
python run_eval.py --max-queries 100 --workers 4

# 完整评估 (1000 条)
python run_eval.py --workers 4
```

## 评估指标

- **Accuracy**: 预测的 arxiv_id 是否正确

## 时间估算 (GLM-5.1)

| 条数 | 单线程 | 4 并发 |
|------|--------|--------|
| 10   | ~10 分钟 | ~3 分钟 |
| 100  | ~100 分钟 | ~25 分钟 |
| 1000 | ~17 小时 | ~4 小时 |
