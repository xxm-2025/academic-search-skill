import json
from pathlib import Path

# 读取已完成的 172 篇论文的 ID
results_file = Path("results/glm-5.1_with_skill_20260519_233840/results.jsonl")
completed_ids = set()
with open(results_file, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data = json.loads(line)
            if not data.get("error"):
                completed_ids.add(data["paper_id"])

print(f"已完成评测的论文数: {len(completed_ids)}")

# 从原始 benchmark 中提取这 172 篇
original_benchmark = Path("data/benchmark_all_v2.jsonl")
subset_benchmark = Path("data/benchmark_subset_172.jsonl")

subset_records = []
with open(original_benchmark, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data = json.loads(line)
            if data["paper_id"] in completed_ids:
                subset_records.append(line)

with open(subset_benchmark, "w", encoding="utf-8") as f:
    for record in subset_records:
        f.write(record)

print(f"已生成子集 benchmark: {subset_benchmark}，共 {len(subset_records)} 篇")
