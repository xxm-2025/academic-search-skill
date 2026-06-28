# ScholarGym 测评环境

基于 [ScholarGym](https://github.com/shenhao-stu/ScholarGym) 构建的测评环境，用于评估 academic-search skill。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API

复制 `.env.example` 为 `.env`，填入你的 API key：

```bash
cp .env.example .env
# 编辑 .env，填入 ZHIPU_API_KEY
```

### 3. 构建 BM25 索引

首次运行需要构建索引（约 5-10 分钟）：

```bash
python build_bm25_index.py
```

### 4. 测试 API 连接

```bash
python run_eval.py --test-api
```

### 5. 运行评估

```bash
# 快速测试（10 条）
python run_eval.py --subset test_fast --max-queries 10

# 完整 Test-Fast（200 条）
python run_eval.py --subset test_fast

# 完整 Test-Hard（100 条）
python run_eval.py --subset test_hard

# 全量测试（2536 条）
python run_eval.py --subset all
```

## 目录结构

```
eval/scholargym/
├── .env.example      # 配置模板
├── .env              # 实际配置（gitignore）
├── config.py         # 配置加载
├── api.py            # LLM API 封装
├── build_bm25_index.py  # 索引构建
├── run_eval.py       # 评估主脚本
├── data/             # 索引数据
│   └── bm25_index.pkl
├── results/          # 评估结果
└── logs/             # 日志
```

## 评估指标

| 指标 | 说明 |
|------|------|
| Recall | 选中论文中 ground-truth 的覆盖率 |
| Precision | 选中论文中 ground-truth 的准确率 |
| F1 | Recall 和 Precision 的调和平均 |
| Ret.Recall | 检索阶段的 Recall |

## 参考

- [ScholarGym Paper](https://arxiv.org/abs/2601.21654)
- [ScholarGym GitHub](https://github.com/shenhao-stu/ScholarGym)
