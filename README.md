# Academic Search Skill

一个 Cursor Agent Skill，用于学术文献调研、引用扩展、Related Work 写作。配套完整的评测体系（Related Work Bench + 搜索质量评测 + ScholarGym + PASA）。

## 目录结构

```
├── skill/                      # Skill 本体（放入 ~/.cursor/skills/ 即可使用）
│   ├── SKILL.md                # 主入口：文献调研 4 步 workflow
│   ├── paper-download-classify.md
│   ├── reference-gap-finder.md
│   ├── write-related-work.md
│   ├── write-survey-review.md
│   └── en/                     # English version
├── eval/                       # 评测体系
│   ├── README.md               # 评测使用说明
│   ├── related_work_bench/     # Related Work 生成质量评测（主评测）
│   ├── search_eval/            # 搜索质量评测核心库
│   ├── scholargym/             # ScholarGym benchmark adapter
│   ├── pasa/                   # PASA benchmark adapter
│   ├── autoresearchbench/      # AutoResearchBench adapter
│   ├── datasets/               # 已构建的 eval cases
│   ├── cursor_sdk_runner.ts    # Cursor SDK 自动测试 runner
│   └── *.py                    # 通用管线脚本
└── experiment/                 # MCP 对比实验
    ├── README.md               # 实验设计与结论
    ├── comparison.md           # 三方对比 (no-MCP vs with-MCP vs gold)
    ├── scripts/                # 复现脚本
    ├── benchmark/              # KEG ground truth
    └── generated/              # 生成结果
```

## 快速开始：使用 Skill

将 `skill/` 文件夹拷贝到 Cursor skills 目录：

```bash
cp -r skill/ ~/.cursor/skills/academic-search/
```

然后在 Cursor 中触发：「帮我找 XX 方向的论文」「文献调研」「写 Related Work」等。

## 重新使用评测体系

### 1. 安装依赖

```bash
# Python
pip install datasets openai rapidfuzz tqdm python-dotenv pymupdf openreview-py requests

# Node（Cursor SDK runner）
npm install --prefix eval
```

### 2. 配置环境变量

创建 `eval/related_work_bench/.env`：

```bash
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-4o

# Semantic Scholar（可选，没有会自动降级 OpenAlex）
S2_API_KEY=your_s2_key

# Web Search - agent 模式需要（serpapi 或 tavily 选一）
SERP_BACKEND=serpapi
SERP_API_KEY=your_serp_key
```

### 3. 数据准备

#### Related Work Bench（主评测）

Benchmark cases（`benchmark_all_v2.jsonl`, `benchmark_subset_172.jsonl`）已包含在 repo 中，可以直接跑评测。

如果需要**从头构建**（含 PDF 下载，约 11GB，耗时 ~30min）：

```bash
cd eval/related_work_bench
python3 data_pipeline.py
```

数据来源：
- ICLR 2026: HuggingFace `davidheineman/iclr-2026`
- ICML 2025 / NeurIPS 2025: OpenReview API（自动下载）

#### 搜索质量评测

```bash
# PASA（需先在 HuggingFace 接受访问条件 + login）
huggingface-cli login
python3 eval/download_datasets.py

# 然后构建 eval cases
python3 eval/prepare_eval_dataset.py \
  --input data/pasa-dataset \
  --source pasa --hard --limit 100 \
  --output eval/datasets/pasa_hard.jsonl
```

#### ScholarGym

```bash
cd eval/scholargym
# 按 README.md 说明下载数据到 data/
```

### 4. 跑评测

#### Related Work Bench

```bash
cd eval/related_work_bench

# Baseline（无 skill）
python3 run_eval.py --no-skill --limit 50

# With skill
python3 run_eval.py --limit 50

# Agent 模式（带搜索）
python3 agent_eval.py --limit 50
```

#### 搜索质量评测（通过 Cursor SDK）

```bash
# Baseline
npx --prefix eval tsx eval/cursor_sdk_runner.ts \
  --cases eval/datasets/pasa_hard.jsonl \
  --output eval/runs/baseline/raw_outputs.jsonl \
  --mode baseline --model composer-2 --cwd "$(pwd)"

# With skill
npx --prefix eval tsx eval/cursor_sdk_runner.ts \
  --cases eval/datasets/pasa_hard.jsonl \
  --output eval/runs/tool/raw_outputs.jsonl \
  --mode tool --model composer-2 --cwd "$(pwd)"

# 打分
python3 eval/normalize_results.py --input eval/runs/baseline/raw_outputs.jsonl --output eval/runs/baseline/predictions.jsonl
python3 eval/score_search.py --cases eval/datasets/pasa_hard.jsonl --predictions eval/runs/baseline/predictions.jsonl --output-dir eval/reports/baseline
```

### 5. 对比结果

```bash
python3 eval/compare_systems.py \
  --baseline eval/reports/baseline/case_scores.jsonl \
  --tool eval/reports/tool/case_scores.jsonl \
  --output-dir eval/reports/comparison
```

## 需要重新下载的数据一览

| 数据 | 大小 | 来源 | 重建命令 |
|------|------|------|---------|
| ICLR/ICML/NeurIPS PDF + metadata | ~11GB | HuggingFace + OpenReview | `data_pipeline.py` |
| PASA dataset | ~200MB | HuggingFace (gated) | `download_datasets.py` |
| ScholarGym data | ~750MB | 见 scholargym/README | 按说明下载 |
| Benchmark JSONL (已含) | 6MB | 上面的 PDF 提取 | 已在 repo 中 |

> **如果只想跑 Related Work Bench 评测**，直接用 repo 里的 `benchmark_subset_172.jsonl` 即可，无需下载任何数据。

## License

MIT
