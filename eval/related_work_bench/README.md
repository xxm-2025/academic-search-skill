# Related Work Benchmark

评测 LLM 基于论文 title + abstract 生成 Related Work 时，citation 集合与原文 gold citations 的 precision / recall / F1。

支持两种评测模式：
- **Baseline** (`run_eval.py`): LLM 纯靠参数知识写 Related Work
- **Agent** (`agent_eval.py`): LLM 通过 function calling 调用 S2 API + SERP 搜索工具，模拟真实 agent 的文献调研 → 写作流程

## 数据集

从多个 AI 顶会采集论文，目标 300+ 篇：

| 会议 | 数据源 | 采集方式 |
|---|---|---|
| ICLR 2026 | HuggingFace `davidheineman/iclr-2026` | `data_pipeline.py` |
| ICML 2026 | OpenReview API | `build_all.py` (通用 OpenReview 适配) |
| NeurIPS 2025 | OpenReview API | `build_all.py` |
| ACL 2025 | OpenReview API | `build_all.py` |

每篇论文提取：title, abstract, related work 原文, gold citation 标题列表（从 related work 引用标记映射到 references 段）。

## 文件结构

```
eval/related_work_bench/
├── config.py           # 所有配置（路径、API keys、模型参数、会议定义）
├── data_pipeline.py    # ICLR 2026 数据采集 + PDF 解析 + citation 抽取
├── icml_adapter.py     # ICML 2026 专用适配器（OpenReview + PyMuPDF）
├── build_all.py        # 多会议统一构建，合并输出 benchmark_all.jsonl
├── search_tools.py     # S2 API + SERP 搜索工具 + OpenAI function schemas
├── run_bench.py        # ★ 统一评测入口（多模型/多模式/断点续传/采样）
├── agent_eval.py       # Agent 模式评测（function calling 搜索增强）
├── run_eval.py         # Baseline 模式评测（纯参数知识）+ citation 提取
├── compare.py          # ★ 多实验结果对比 + Leaderboard + LaTeX 表格
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量模板
├── .env                # 实际配置 (gitignored)
├── data/               # 缓存数据 (gitignored)
│   ├── iclr2026/
│   │   ├── pdfs/
│   │   └── benchmark.jsonl
│   ├── icml2026/
│   │   ├── pdfs/
│   │   └── benchmark.jsonl
│   ├── neurips2025/
│   ├── acl2025/
│   └── benchmark_all_v2.jsonl  # 合并后的完整数据集 (810 篇)
└── results/            # 评测结果 (gitignored)
```

## 使用方式

### 1. 安装依赖

```bash
pip install datasets openai rapidfuzz tqdm python-dotenv pymupdf openreview-py requests
```

### 2. 配置 API

```bash
cp .env.example .env
# 编辑 .env 填入:
#   LLM_API_KEY    (必填) - LLM API key
#   S2_API_KEY     (可选) - Semantic Scholar API key，提升速率限制
#   SERP_API_KEY   (可选) - SerpAPI key，启用 Google Scholar 搜索
#   TAVILY_API_KEY (可选) - Tavily key，替代 SerpAPI
```

### 3. 构建数据集（目标 300+ 篇）

```bash
# 全量构建所有配置会议
python build_all.py

# 仅特定会议
python build_all.py --venues "ICLR 2026" "ICML 2026"

# 每个会议限制数量（快速测试）
python build_all.py --max-papers-per-venue 20
```

### 4. 运行评测（推荐使用 run_bench.py）

```bash
# ★ 单模型 baseline 全量评测
python run_bench.py --models gpt-4o

# ★ 多模型对比（逗号分隔）
python run_bench.py --models gpt-4o,claude-3.5-sonnet,glm-5.1

# ★ Agent 模式 + 采样 50 篇
python run_bench.py --mode agent --models glm-5.1 --sample 50

# ★ 断点续传（继续上次未完成的）
python run_bench.py --models gpt-4o --resume --output results/gpt-4o_20260518_150000

# ★ ICLR 子集 + 限制 gold citation 范围
python run_bench.py --models gpt-4o --venue "ICLR 2026" --min-gold 5 --max-gold 20

# Dry run（只预览配置不跑）
python run_bench.py --models gpt-4o --sample 10 --dry-run
```

也可使用底层脚本（适合自定义场景）：

```bash
# Baseline 模式（纯参数知识）
python run_eval.py --input data/benchmark_all_v2.jsonl --max-papers 5 --workers 1

# Agent 模式（搜索增强）
python agent_eval.py --input data/benchmark_all_v2.jsonl --max-papers 5 --workers 1
```

### 5. 查看 & 对比结果

```bash
# ★ 生成 Leaderboard（扫描 results/ 下所有实验）
python compare.py

# ★ 带 LaTeX 表格
python compare.py --latex

# ★ 指定实验对比
python compare.py --dirs results/gpt-4o_20260518 results/glm-5.1_20260518

# ★ 论文级别对比（找差异最大的论文）
python compare.py --paper-compare results/gpt-4o_20260518 results/glm-5.1_20260518

# 按 Recall 排序
python compare.py --sort-by recall
```

## 评测指标

对每篇论文 i:
- `precision_i = |gold ∩ gen| / |gen|` -- 生成的 citations 中有多少是正确的
- `recall_i = |gold ∩ gen| / |gold|` -- gold citations 中有多少被生成出来了
- `f1_i = 2 * P * R / (P + R)`

聚合方式: Macro-average（所有论文的 metric 均值）

匹配方式: `rapidfuzz.fuzz.token_sort_ratio`，阈值 85

## Pipeline 流程

### 数据管线

```
[HuggingFace / OpenReview API] → [下载 PDF] → [PyMuPDF 提取全文]
    → [Section 切分] → [定位 Related Work + References]
    → [抽取 citation markers] → [映射到 reference titles]
    → [生成 benchmark.jsonl]
```

### Baseline 评测

```
[benchmark.jsonl] → [注入 skill prompt] → [LLM 生成 Related Work]
    → [提取 generated citations] → [Fuzzy title matching vs gold]
    → [Precision / Recall / F1] → [report.md]
```

### Agent 评测

```
[benchmark.jsonl] → [注入 agent prompt + tool schemas]
    → [LLM function calling 循环]:
        LLM → search_papers(query) → S2 API → results
        LLM → get_paper_references(id) → S2 API → results
        LLM → web_search(query) → SERP → results
        ... (max N turns)
        LLM → 最终输出 Related Work
    → [提取 generated citations] → [Fuzzy matching vs gold]
    → [Precision / Recall / F1] → [report.md]
```

## Agent 搜索工具

| 工具 | 后端 | 功能 |
|---|---|---|
| `search_papers` | Semantic Scholar API | 论文关键词搜索，支持年份过滤 |
| `get_paper_details` | Semantic Scholar API | 获取论文详细信息（标题、摘要、引用数） |
| `get_paper_citations` | Semantic Scholar API | 前向引用扩展（谁引用了这篇论文） |
| `get_paper_references` | Semantic Scholar API | 反向引用追溯（这篇论文引用了谁） |
| `web_search` | SerpAPI / Tavily | 网络搜索补充 |

## 对比实验设计

| 维度 | Baseline | Agent |
|---|---|---|
| 知识来源 | 参数知识 | S2 API + SERP 检索 |
| 引用真实性 | 可能编造 | 基于检索的真实论文 |
| 预期 Recall | 低（新论文难回忆） | 高（搜索可发现） |
| 预期 Precision | 中（可能产生幻觉论文） | 高（引用搜索确认的论文） |
| 耗时 | 快（1 次 API 调用） | 慢（多轮工具调用） |
| 成本 | 低 | 高（LLM + S2 + SERP） |
