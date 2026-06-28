import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from run_eval import EvalResult, generate_report, evaluate_related_work_quality

def process_paper(r: dict, abstract: str, gold_related_work: str, target_dir: Path) -> EvalResult:
    if r.get("error"):
        return EvalResult(**r)
        
    gen_file = target_dir / "generated" / f"{r['paper_id']}.md"
    gen_text = gen_file.read_text(encoding="utf-8") if gen_file.exists() else ""
        
    scores = evaluate_related_work_quality(r["title"], abstract, gen_text, gold_related_work)
    
    r["score_coherence"] = scores["coherence_score"]
    r["score_critical_analysis"] = scores["critical_analysis_score"]
    r["score_relevance"] = scores["relevance_score"]
    r["judge_reason"] = scores["reason"]
    r["generated_text"] = gen_text
    
    return EvalResult(**r)

def main():
    target_dir = Path("results/glm-5.1_with_skill_20260519_233840")
    results_file = target_dir / "results.jsonl"
    
    print("Loading abstracts and ground truth...")
    abstracts = {}
    gold_rws = {}
    with open("data/benchmark_all_v2.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                abstracts[d["paper_id"]] = d.get("abstract", "")
                gold_rws[d["paper_id"]] = d.get("related_work", "")
                
    print("Loading existing results...")
    results = []
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
                
    print(f"Re-judging {len(results)} papers...")
    eval_results = []
    
    # Use ThreadPoolExecutor to speed up API calls
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(process_paper, r, abstracts.get(r["paper_id"], ""), gold_rws.get(r["paper_id"], ""), target_dir): r
            for r in results
        }
        
        for i, future in enumerate(as_completed(futures)):
            eval_results.append(future.result())
            print(f"Completed {i+1}/{len(results)}")
            
    # Re-generate report
    generate_report(eval_results, target_dir, "glm-5.1_with_skill")
    print("Re-judge complete! Check the updated report.md.")

if __name__ == "__main__":
    main()
