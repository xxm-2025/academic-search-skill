import json
from pathlib import Path
import config

def remove_bad(mode: str):
    safe_model = "glm-5.1"
    dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_{mode}" in d.name], key=lambda x: x.name, reverse=True)
    if not dirs: return
    results_file = dirs[0] / "results.jsonl"
    
    good_lines = []
    bad_count = 0
    with open(results_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            d = json.loads(line)
            # 判定为 bad 的条件：生成数量<=2，或者 judge 打分为 0，或者有 error
            if d.get("num_generated", 0) <= 2 or d.get("score_coherence", 0.0) == 0.0 or d.get("error", "") != "":
                bad_count += 1
            else:
                good_lines.append(line)
                
    with open(results_file, "w", encoding="utf-8") as f:
        for line in good_lines:
            f.write(line)
            
    print(f"Removed {bad_count} bad cases from {mode}. Remaining good cases: {len(good_lines)}")

if __name__ == "__main__":
    remove_bad("no_skill")
    remove_bad("with_skill")
