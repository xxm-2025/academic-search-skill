import json
import time
import requests
from pathlib import Path
from rapidfuzz import fuzz
from tqdm import tqdm

def search_openalex(title: str) -> bool:
    url = "https://api.openalex.org/works"
    params = {
        "search": title,
        "per-page": 5,
        "select": "id,title",
        "mailto": "test@example.com"
    }
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                results = response.json().get("results", [])
                if not results: return False
                for r in results:
                    ret_title = r.get("title", "")
                    if not ret_title: continue
                    score = fuzz.token_sort_ratio(title.lower(), ret_title.lower())
                    if score >= 70 or title.lower() in ret_title.lower() or ret_title.lower() in title.lower():
                        return True
                return False
            elif response.status_code == 429:
                time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return False

def verify_results(results_file: Path):
    print(f"Verifying {results_file.name}...")
    total_generated = 0
    hallucinations = 0
    with open(results_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for line in tqdm(lines):
        if not line.strip(): continue
        data = json.loads(line)
        gen_titles = data.get("generated_titles", [])
        gold_titles = data.get("gold_titles", [])
        for title in gen_titles:
            # 放宽过滤条件，只过滤极短的或明显是提示词的
            if len(title.split()) < 2 or title.startswith("完整英文原标题") or "proposed inserting lightweight parallel adapter" in title or "The observation that not all layers contribute" in title: continue
            total_generated += 1
            is_in_gold = any(fuzz.token_sort_ratio(title.lower(), g.lower()) > 80 for g in gold_titles)
            if is_in_gold: continue
            if not search_openalex(title):
                hallucinations += 1
                print(f"\n[Fake] {title}")
    if total_generated > 0:
        print(f"\nTotal checked: {total_generated}, Fake: {hallucinations}, Hallucination Rate: {hallucinations/total_generated:.2%}")

if __name__ == "__main__":
    import config
    safe_model = "glm-5.1"
    dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_no_skill" in d.name], key=lambda x: x.name, reverse=True)
    if dirs: verify_results(dirs[0] / "results.jsonl")
