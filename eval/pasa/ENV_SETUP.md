# PaSa 官方测评环境配置

这份配置用于运行：

```bash
python3 eval/pasa/run_official_glm.py ...
```

该脚本复用 PaSa 官方 `PaperAgent` / `utils.py` / `cs_paper_2nd.zip`，只把官方本地 `pasa-7b-crawler/selector` 替换成 GLM-5.1 API adapter。

## 1. 创建 `.env`

在项目根目录运行：

```bash
cp eval/pasa/.env.example eval/pasa/.env
```

然后打开：

```text
eval/pasa/.env
```

填入你的 key。

## 2. 需要填写的字段

### GLM / Zhipu

```bash
LLM_MODEL_NAME=glm-5.1
ZHIPU_API_KEY=你的智谱API_KEY
ZHIPU_BASE_URL=https://open.bigmodel.cn/api/paas/v4
```

这个 key 用于：

- Crawler agent 生成 search query / expand section
- Selector agent 判断 paper 是否相关

### Serper / Google Search

```bash
PASA_GOOGLE_KEY=你的SERPER_API_KEY
SERPER_API_KEY=你的SERPER_API_KEY
```

两个字段填同一个 Serper key 即可。PaSa 官方代码实际调用的是：

```text
https://google.serper.dev/search
```

`PASA_GOOGLE_KEY` 是我们 adapter 优先读取的字段；`SERPER_API_KEY` 是通用字段，保留它方便后续复用。

## 3. 检查数据路径

### 如果使用 SerpAPI.com

PaSa 原代码默认是 Serper.dev。我们在 `run_official_glm.py` 里做了最小 monkeypatch：
如果配置了 `SERPAPI_API_KEY` 或 `SERP_API_KEY`，会只替换 Google 搜索 backend，
其余 PaSa 官方流程不变。

```bash
SERP_API_KEY=你的SERPAPI_KEY
# 或
SERPAPI_API_KEY=你的SERPAPI_KEY
```

报告结果时建议标注：

```text
PaSa official framework with Google search via SerpAPI backend.
```

当前 PaSa 数据应该在：

```text
data/raw/pasa-full
```

里面应包含：

```text
AutoScholarQuery/test.jsonl
RealScholarQuery/test.jsonl
paper_database/id2paper.json
paper_database/cs_paper_2nd.zip
```

一般不用改。如果你移动了数据，再改：

```bash
PASA_DATA_DIR=data/raw/pasa-full
```

## 4. 跑一个官方框架 smoke test

先只跑 1 条，降低 Serper 和 GLM 消耗：

```bash
python3 eval/pasa/run_official_glm.py \
  --dataset realscholar_test \
  --condition no_skill \
  --max-queries 1 \
  --expand-layers 1 \
  --search-queries 3 \
  --search-papers 5 \
  --expand-papers 5 \
  --output eval/pasa/results/pasa_official_smoke_no_skill
```

如果跑通，会在输出目录生成：

```text
0.json
```

这个 JSON 是 PaSa 官方树状输出，后续可用官方 `metrics.py` 计算指标。

## 5. 跑 A/B

无 skill：

```bash
python3 eval/pasa/run_official_glm.py \
  --dataset realscholar_test \
  --condition no_skill \
  --output eval/pasa/results/pasa_official_realscholar_no_skill
```

有 skill：

```bash
python3 eval/pasa/run_official_glm.py \
  --dataset realscholar_test \
  --condition with_skill \
  --output eval/pasa/results/pasa_official_realscholar_with_skill
```

## 6. 注意事项

- `.env` 里有密钥，不要提交。
- 先跑 `RealScholarQuery`，只有 50 条，更接近真实用户 query。
- `AutoScholarQuery/test` 有 1000 条，适合后续规模化。
- PaSa 官方流程会访问 Serper、arXiv、ar5iv，速度和稳定性会受外部服务影响。
- 如果只想做静态、可复现 baseline，用 `eval/pasa/run_eval.py`；如果要尽量复现 PaSa 原论文环境，用 `run_official_glm.py`。
