import json
from pathlib import Path
from run_eval import match_citations, EvalResult, generate_report

def recalculate_f1(results_dir: Path):
    results_file = results_dir / "results.jsonl"
    if not results_file.exists():
        print(f"File not found: {results_file}")
        return

    results = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    new_eval_results = []
    for r in results:
        if r.get("error"):
            new_eval_results.append(EvalResult(**r))
            continue

        gold_titles = r.get("gold_titles", [])
        generated_titles = r.get("generated_titles", [])
        
        # Recalculate with new relaxed matching rules
        num_matched, matched_pairs = match_citations(gold_titles, generated_titles)
        
        num_gold = len(gold_titles)
        num_gen = len(generated_titles)
        precision = num_matched / num_gen if num_gen > 0 else 0.0
        recall = num_matched / num_gold if num_gold > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        r["num_matched"] = num_matched
        r["precision"] = round(precision, 4)
        r["recall"] = round(recall, 4)
        r["f1"] = round(f1, 4)
        r["matched_pairs"] = matched_pairs
        
        new_eval_results.append(EvalResult(**r))

    # Overwrite results.jsonl
    with open(results_file, "w", encoding="utf-8") as f:
        for r in new_eval_results:
            import dataclasses
            f.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")

    # Regenerate report
    run_name = results_dir.name
    generate_report(new_eval_results, results_dir, run_name)
    print(f"Recalculated F1 for {run_name}")

if __name__ == "__main__":
    import sys
    dirs = [
        Path("results/glm-5.1_no_skill_20260520_214523"),
        Path("results/glm-5.1_with_skill_20260520_214532")
    ]
    for d in dirs:
        recalculate_f1(d)
