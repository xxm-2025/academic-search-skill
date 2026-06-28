"""构建「放宽 gold」= 被引 ∪ 共引邻居。

动机：单篇论文实际挑的那 ~13 篇引用很个人化，用它当唯一 ground truth 对"查漏补缺"
不公平——很多同样相关的奠基/竞品论文只是作者没列。更贴近真实场景的判定是：
**一篇被推荐的论文，只要落在目标论文的"引用邻域"里就算正确。**

构造（全部经 Semantic Scholar）：
  1. 把每条 strict gold 标题解析成 S2 paperId（标题搜索 + 模糊校验）。
  2. 对每个 gold paper 取其参考文献（它自己引了谁）。
  3. relaxed_gold = strict_gold ∪ {被 ≥COCITE_MIN 个 gold paper 共同引用的论文}。
     —— 即该领域被反复引用的"共识邻居"（奠基/竞品）。

输出: JSON  {paper_id: [relaxed_gold_titles...]}

用法:
    python build_relaxed_gold.py --input data/_tmp_5papers.jsonl --out data/relaxed_gold_5.json
    python build_relaxed_gold.py --input data/benchmark_subset_172.jsonl --out data/relaxed_gold_172.json --limit 30
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz

from data_pipeline import load_benchmark
from gap_finder_eval import clean_gold_title
from run_eval import normalize_for_matching
from search_tools import search_papers, get_paper_references

COCITE_MIN = 2          # 被 ≥N 个 gold 共同引用才算共引邻居
MAX_REFS_PER_GOLD = 50


def resolve_title_to_id(title: str):
    """标题 → S2 paperId（取 top 命中并模糊校验）。"""
    try:
        data = json.loads(search_papers(title, limit=3))
    except Exception:
        return None
    tnorm = normalize_for_matching(title)
    for p in data.get("papers", []):
        cand = normalize_for_matching(p.get("title", ""))
        if cand and fuzz.token_sort_ratio(tnorm, cand) >= 80:
            return p.get("paper_id"), p.get("title")
    return None


def build_for_paper(paper) -> list[str]:
    strict = [clean_gold_title(t) for t in paper.gold_citation_titles]
    strict = [t for t in strict if len(t) >= 8]

    ref_title_counter: Counter = Counter()
    ref_title_display: dict[str, str] = {}
    resolved = 0
    for gt in strict:
        r = resolve_title_to_id(gt)
        if not r:
            continue
        pid, _ = r
        if not pid:
            continue
        resolved += 1
        try:
            refs = json.loads(get_paper_references(pid, limit=MAX_REFS_PER_GOLD)).get("references", [])
        except Exception:
            refs = []
        for ref in refs:
            rt = (ref.get("title") or "").strip()
            if len(rt) < 8:
                continue
            key = normalize_for_matching(rt)
            ref_title_counter[key] += 1
            ref_title_display.setdefault(key, rt)

    cocited = [ref_title_display[k] for k, c in ref_title_counter.items() if c >= COCITE_MIN]

    # 合并 strict + 共引邻居（按归一化去重）
    seen, relaxed = set(), []
    for t in strict + cocited:
        k = normalize_for_matching(t)
        if k and k not in seen:
            seen.add(k)
            relaxed.append(t)
    print(f"  {paper.paper_id}: strict={len(strict)} resolved={resolved} "
          f"cocited+={len(cocited)} relaxed={len(relaxed)}")
    return relaxed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 篇（0=全部）")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    papers = load_benchmark(Path(args.input))
    if args.limit > 0:
        papers = papers[: args.limit]

    out_path = Path(args.out)
    result: dict[str, list[str]] = {}
    if args.resume and out_path.exists():
        result = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"resume: 已有 {len(result)} 篇")

    for i, p in enumerate(papers):
        if p.paper_id in result:
            continue
        print(f"[{i+1}/{len(papers)}] {p.title[:60]}")
        result[p.paper_id] = build_for_paper(p)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成: {len(result)} 篇 → {out_path}")
    avg = sum(len(v) for v in result.values()) / max(1, len(result))
    print(f"平均 relaxed gold 数: {avg:.1f}")


if __name__ == "__main__":
    main()
