#!/bin/bash

export SEARCH_BACKEND=openalex
export ENABLE_ARXIV_FALLBACK=0

echo "============================================================"
echo "开始在 172 篇子集上跑 no_skill"
echo "============================================================"

python3 run_bench.py --mode no_skill --workers 1 --input data/benchmark_subset_172.jsonl

echo "============================================================"
echo "评测完成！"
echo "============================================================"
