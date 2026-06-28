import json
import time
import requests
from pathlib import Path
from rapidfuzz import fuzz
from tqdm import tqdm

def search_openalex(title: str) -> bool:
    """搜索 OpenAlex，判断文献是否存在。"""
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
                data = response.json()
                results = data.get("results", [])
                if not results:
                    return False
                    
                # 验证返回的标题是否和查询的标题足够相似
                for r in results:
                    ret_title = r.get("title", "")
                    if not ret_title: continue
                    score = fuzz.token_sort_ratio(title.lower(), ret_title.lower())
                    if score >= 70 or title.lower() in ret_title.lower() or ret_title.lower() in title.lower():
                        return True
                return False
            elif response.status_code == 429:
                time.sleep(2 ** attempt)
            else:
                return False
        except Exception:
            time.sleep(2 ** attempt)
    return False

def verify_results(results_file: Path):
    print(f"Verifying citations in {results_file.name}...")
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
            # 过滤掉一些明显不是标题的短语
            if len(title.split()) < 3 or title.startswith("完整英文原标题"):
                continue
                
            total_generated += 1
            
            # 如果在 gold 里面，肯定是真实的
            is_in_gold = any(fuzz.token_sort_ratio(title.lower(), g.lower()) > 80 for g in gold_titles)
            if is_in_gold:
                continue
                
            # 否则去 OpenAlex 查
            exists = search_openalex(title)
            if not exists:
                hallucinations += 1
                
    if total_generated > 0:
        hallucination_rate = hallucinations / total_generated
        print(f"\nTotal valid generated citations checked: {total_generated}")
        print(f"Hallucinated citations: {hallucinations}")
        print(f"Hallucination Rate: {hallucination_rate:.2%}")
        print(f"Real Citation Rate: {1 - hallucination_rate:.2%}")
    else:
        print("No generated citations found.")

if __name__ == "__main__":
    # 验证最新的 no_skill 结果
    import config
    safe_model = "glm-5.1"
    dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_no_skill" in d.name], key=lambda x: x.name, reverse=True)
    if dirs:
        verify_results(dirs[0] / "results.jsonl")
