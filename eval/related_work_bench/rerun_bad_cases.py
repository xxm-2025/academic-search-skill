import json
import time
from pathlib import Path
from run_bench import evaluate_paper, build_agent_system_prompt
from run_eval import PaperRecord, EvalResult
from dataclasses import asdict
import config

def get_bad_papers(results_file: Path):
    bad_ids = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            d = json.loads(line)
            if d.get("num_generated", 0) <= 2 or d.get("score_coherence", 0.0) == 0.0 or d.get("error", "") != "":
                bad_ids.append(d.get("paper_id"))
    return bad_ids

def rerun_mode(mode: str):
    data_file = Path("data/benchmark_all_v2.jsonl")
    safe_model = "glm-5.1"
    dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_{mode}" in d.name], key=lambda x: x.name, reverse=True)
    if not dirs:
        print(f"No results dir found for {mode}")
        return
    results_dir = dirs[0]
    results_file = results_dir / "results.jsonl"

    bad_ids = get_bad_papers(results_file)
    print(f"Found {len(bad_ids)} bad papers for {mode}.")
    if not bad_ids:
        return

    # Load all papers
    all_papers = {}
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            all_papers[data["paper_id"]] = PaperRecord(**data)

    with_skill = (mode == "with_skill")
    system_prompt = build_agent_system_prompt(with_skill=with_skill)

    for i, paper_id in enumerate(bad_ids):
        if paper_id not in all_papers:
            continue
        
        target_paper = all_papers[paper_id]
        print(f"[{i+1}/{len(bad_ids)}] Re-evaluating {paper_id} ({mode})...")
        
        result = evaluate_paper(target_paper, system_prompt, safe_model)
        print(f"  -> New Result: F1={result.f1:.4f}, Gen={result.num_generated}, Error={result.error}")

        # Update file inline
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

if __name__ == "__main__":
    rerun_mode("no_skill")
    rerun_mode("with_skill")
    print("All bad cases re-run completed.")
