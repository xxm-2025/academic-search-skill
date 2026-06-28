import json
import time
from pathlib import Path
from run_bench import evaluate_paper, build_agent_system_prompt
from run_eval import PaperRecord, EvalResult
from dataclasses import asdict
import config

def rerun_paper(paper_id: str, mode: str):
    data_file = Path("data/benchmark_all_v2.jsonl")
    safe_model = "glm-5.1"
    dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_{mode}" in d.name], key=lambda x: x.name, reverse=True)
    if not dirs:
        print(f"No results dir found for {mode}")
        return
    results_dir = dirs[0]
    results_file = results_dir / "results.jsonl"

    target_paper = None
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data["paper_id"] == paper_id:
                target_paper = PaperRecord(**data)
                break

    if not target_paper:
        print(f"Paper {paper_id} not found!")
        return

    print(f"\nRe-evaluating {paper_id} with mode: {mode}...")
    with_skill = (mode == "with_skill")
    system_prompt = build_agent_system_prompt(with_skill=with_skill)
    result = evaluate_paper(target_paper, system_prompt, safe_model)

    print(f"New Result: F1={result.f1}, Gen={result.num_generated}, Error={result.error}")

    lines = []
    with open(results_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with open(results_file, "w", encoding="utf-8") as f:
        for line in lines:
            if not line.strip(): continue
            data = json.loads(line)
            if data["paper_id"] == paper_id:
                d = asdict(result)
                gen_text = d.pop("generated_text", "")
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                if gen_text:
                    gen_dir = results_dir / "generated"
                    gen_dir.mkdir(parents=True, exist_ok=True)
                    (gen_dir / f"{result.paper_id}.md").write_text(gen_text, encoding="utf-8")
            else:
                f.write(line)
    print(f"Updated results.jsonl for {mode}")

if __name__ == "__main__":
    # The two papers that failed
    rerun_paper("wvxq3qNzHB", "no_skill")
    rerun_paper("wwA0X3UfAn", "with_skill")
