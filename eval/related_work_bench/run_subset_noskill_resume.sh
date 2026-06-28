#!/bin/bash

export SEARCH_BACKEND=openalex
export ENABLE_ARXIV_FALLBACK=0

echo "============================================================"
echo "续跑 172 篇子集 (no_skill)"
echo "============================================================"

python3 run_bench.py --mode no_skill --workers 1 --input data/benchmark_subset_172.jsonl --resume --model glm-5.1

echo "============================================================"
echo "评测完成！"
echo "============================================================"
