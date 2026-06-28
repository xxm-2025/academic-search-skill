# Academic Search Eval

这套代码只评估“搜索质量”：输入 query，输出 paper list，然后和 benchmark gold papers 计算 Recall / Precision / F1。PDF 下载、分类、Related Work 写作不在第一阶段里评估。

## 目录

```text
eval/
├── prepare_eval_dataset.py   # 原始数据集 -> 统一 cases JSONL
├── run_command_runner.py      # 通用 CLI runner
├── cursor_sdk_runner.ts       # Cursor SDK runner
├── normalize_results.py       # raw 输出 -> predictions JSONL
├── score_search.py            # predictions -> metrics
├── compare_systems.py         # baseline vs tool 差值
├── search_eval/               # 评估核心库
├── datasets/                  # 生成后的 eval cases
├── runs/                      # baseline/tool 原始输出和规范输出
└── reports/                   # 指标报告
```

## 统一输入格式

```json
{
  "case_id": "pasa_real_001",
  "source": "pasa_real",
  "query": "Which studies have focused on ...?",
  "gold_papers": [
    {
      "title": "Paper Title",
      "authors": "Author A et al.",
      "year": 2024,
      "url": "https://arxiv.org/abs/....",
      "arxiv_id": "2501.10120",
      "doi": null
    }
  ],
  "query_date": "2024-10-01",
  "metadata": {
    "difficulty": 0.72
  }
}
```

## 下载 PASA

先去网页接受访问条件：

```text
https://huggingface.co/datasets/CarlanLark/pasa-dataset
```

然后在项目根目录运行：

```bash
pip install -U huggingface_hub datasets
huggingface-cli login
huggingface-cli download CarlanLark/pasa-dataset \
  --repo-type dataset \
  --local-dir data/pasa-dataset
```

## 准备 eval cases

PASA 文件拿到后先试这个：

```bash
python3 eval/prepare_eval_dataset.py \
  --input data/pasa-dataset \
  --source pasa \
  --hard \
  --limit 100 \
  --output eval/datasets/pasa_hard.jsonl
```

如果 PASA 下载出来包含多个 split，建议分别转：

```bash
python3 eval/prepare_eval_dataset.py \
  --input data/pasa-dataset \
  --source pasa_auto \
  --hard \
  --limit 50 \
  --output eval/datasets/pasa_auto_hard.jsonl
```

脚本会递归读取 `.json` / `.jsonl`。如果下载下来是 `.parquet`，先用 `datasets` 转成 JSONL，或者把文件结构给我，我再按实际 schema 补专门 importer。

## 跑 Cursor SDK 自动测试

安装 JS 依赖：

```bash
npm --prefix eval install
```

配置 Cursor API key：

```bash
export CURSOR_API_KEY="cursor_..."
```

从项目根目录跑 baseline：

```bash
npx --prefix eval tsx eval/cursor_sdk_runner.ts \
  --cases eval/datasets/pasa_hard.jsonl \
  --output eval/runs/baseline/raw_outputs.jsonl \
  --system baseline_cursor \
  --mode baseline \
  --max-papers 50 \
  --model composer-2 \
  --cwd "$(pwd)"
```

跑 tool 组：

```bash
npx --prefix eval tsx eval/cursor_sdk_runner.ts \
  --cases eval/datasets/pasa_hard.jsonl \
  --output eval/runs/tool/raw_outputs.jsonl \
  --system academic_search_tool \
  --mode tool \
  --max-papers 50 \
  --model composer-2 \
  --cwd "$(pwd)"
```

## 用任意外部 CLI 自动测试

只要命令能从 stdin 读取 prompt，就可以用：

```bash
python3 eval/run_command_runner.py \
  --cases eval/datasets/pasa_hard.jsonl \
  --output eval/runs/baseline/raw_outputs.jsonl \
  --system baseline_cursor \
  --mode baseline \
  --max-papers 50 \
  --timeout-sec 600 \
  your-command-here
```

## 规范化和打分

```bash
python3 eval/normalize_results.py \
  --input eval/runs/baseline/raw_outputs.jsonl \
  --output eval/runs/baseline/predictions.jsonl \
  --system baseline_cursor

python3 eval/score_search.py \
  --cases eval/datasets/pasa_hard.jsonl \
  --predictions eval/runs/baseline/predictions.jsonl \
  --output-dir eval/reports/baseline
```

tool 组同理：

```bash
python3 eval/normalize_results.py \
  --input eval/runs/tool/raw_outputs.jsonl \
  --output eval/runs/tool/predictions.jsonl \
  --system academic_search_tool

python3 eval/score_search.py \
  --cases eval/datasets/pasa_hard.jsonl \
  --predictions eval/runs/tool/predictions.jsonl \
  --output-dir eval/reports/tool
```

比较两组：

```bash
python3 eval/compare_systems.py \
  --baseline eval/reports/baseline/case_scores.jsonl \
  --tool eval/reports/tool/case_scores.jsonl \
  --output-dir eval/reports/comparison
```

## 本地自测

```bash
python3 eval/score_search.py \
  --cases eval/examples/example_cases.jsonl \
  --predictions eval/examples/example_predictions.jsonl \
  --output-dir eval/reports/example
```

预期 `Recall@20/50`、`Precision@20`、`F1@20` 都是 `1.0`。
