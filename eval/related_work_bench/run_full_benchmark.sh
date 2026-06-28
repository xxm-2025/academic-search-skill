#!/bin/bash

# 强制使用 OpenAlex 后端，并关闭 arXiv fallback 以避免额外的网络请求
export SEARCH_BACKEND=openalex
export ENABLE_ARXIV_FALLBACK=0

echo "============================================================"
echo "开始全量 Benchmark 评测 (共 288 篇有效论文)"
echo "============================================================"

# run_bench.py 的 --mode both 参数原生支持先跑 with_skill，再跑 no_skill，
# 并在最后自动生成 A/B 对比报告 (ab_comparison_*.json)
# 不加 --sample 参数即代表跑全量数据
python3 run_bench.py --mode both --workers 1

echo "============================================================"
echo "评测完成！"
echo "============================================================"
