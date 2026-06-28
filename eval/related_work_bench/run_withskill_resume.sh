#!/bin/bash

export SEARCH_BACKEND=openalex
export ENABLE_ARXIV_FALLBACK=0

echo "============================================================"
echo "续跑全量 Benchmark (with_skill, 串行)"
echo "============================================================"

python3 run_bench.py --mode with_skill --workers 1 --resume --model glm-5.1

echo "============================================================"
echo "评测完成！"
echo "============================================================"
