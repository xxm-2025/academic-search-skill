import json
import time
from pathlib import Path
from run_bench import evaluate_paper, build_agent_system_prompt
from run_eval import PaperRecord, EvalResult
from dataclasses import asdict

paper_id = "wvT56qK50w"
data_file = Path("data/benchmark_all_v2.jsonl")
# 找到最新的 with_skill 结果文件
import config
safe_model = "glm-5.1"
mode = "with_skill"
dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_{mode}" in d.name], key=lambda x: x.name, reverse=True)
if not dirs:
    print("No results dir found")
    exit(1)
results_dir = dirs[0]
results_file = results_dir / "results.jsonl"

# 1. Load paper
target_paper = None
with open(data_file, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        if data["paper_id"] == paper_id:
            target_paper = PaperRecord(**data)
            break

if not target_paper:
    print("Paper not found!")
    exit(1)

# 2. Run eval
print(f"Re-evaluating {paper_id} with_skill...")
system_prompt = build_agent_system_prompt(with_skill=True)
result = evaluate_paper(target_paper, system_prompt, "glm-5.1")

print(f"New Result: F1={result.f1}, Gen={result.num_generated}, Error={result.error}")

# 3. Update results.jsonl
lines = []
with open(results_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

with open(results_file, "w", encoding="utf-8") as f:
    for line in lines:
        if not line.strip(): continue
        data = json.loads(line)
        if data["paper_id"] == paper_id:
            # Replace
            d = asdict(result)
            gen_text = d.pop("generated_text", "")
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            
            # Update markdown file
            if gen_text:
                gen_dir = results_dir / "generated"
                gen_dir.mkdir(parents=True, exist_ok=True)
                (gen_dir / f"{result.paper_id}.md").write_text(gen_text, encoding="utf-8")
        else:
            f.write(line)
print("Updated results.jsonl")
