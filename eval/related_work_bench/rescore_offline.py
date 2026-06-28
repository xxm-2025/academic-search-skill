"""离线重打分：用「改进后的 gold 清洗 + 匹配」重新评估已保存的生成输出。

不需要 LLM，纯粹隔离「评测指标 bug」与「检索能力不足」两个因素：
  - 跑已有 results/<run>/generated/*.md（agent 真实输出）
  - 对比 OLD vs NEW 的 gold 清洗 / 匹配 → 看 metric-only 能拉多少 F1

用法:
    python rescore_offline.py --run results/glm51_gapfinder_basic_final --raw data/_tmp_5papers.jsonl
"""

import argparse
import json
import re
from pathlib import Path

from rapidfuzz import fuzz

from run_eval import extract_generated_citations, normalize_for_matching
from gap_finder_eval import clean_gold_title as OLD_clean
from run_eval import match_citations as OLD_match


# ============================================================================
# NEW gold 清洗：拆分被 PDF 解析粘连的多条引用 + 去 venue/页码/行号噪声
# ============================================================================

_VENUE_CUT = re.compile(
    r"\.\s+(?:In\s+(?:Proceedings|the\s+|\d{4})|"
    r"Advances\s+in\s+Neural|"
    r"Transactions\s+on|"
    r"International\s+(?:Conference|Journal)|"
    r"IEEE|ACM|arXiv|Journal\s+of|Proceedings\s+of|"
    r"NeurIPS|ICML|ICLR|ACL|EMNLP|CVPR|ICCV|ECCV|AAAI|IJCAI|NAACL)",
    re.IGNORECASE,
)


def clean_gold_title_new(title: str) -> str:
    """更激进地把 gold title 收敛到「第一条引用的纯标题」。

    步骤：
      1. 删页眉/行号噪声（"Published as...", "Under review...", 连续页码/行号）
      2. 在第一个 venue 关键词处截断（多条引用粘连时只保留第一条的标题）
      3. 去首尾标点
    """
    t = title.strip()
    # 删页眉污染
    t = re.split(r"\b(?:Published as|Under review|Anonymous|Anonymized)\b", t, maxsplit=1, flags=re.IGNORECASE)[0]
    # 删连续页码/行号块（如 "12 648 649 650 ..."）
    t = re.sub(r"\b\d{2,4}(?:\s+\d{2,4}){2,}.*$", "", t)
    t = re.sub(r",?\s*pp?\.\s*\d+.*$", "", t, flags=re.IGNORECASE)
    # venue 截断：保留第一条引用标题
    m = _VENUE_CUT.search(t)
    if m and m.start() > 12:
        t = t[: m.start()]
    t = re.sub(r"\s{2,}", " ", t).strip().rstrip(".,;")
    return t


# ============================================================================
# NEW 匹配：去掉「2 词重叠」的噪声软匹配，保留准确的 fuzzy + 子串
# ============================================================================

def match_citations_new(gold_titles, generated_titles, hard_thr=82):
    if not gold_titles or not generated_titles:
        return 0.0, []
    gold_n = [normalize_for_matching(t) for t in gold_titles]
    gen_n = [normalize_for_matching(t) for t in generated_titles]

    scores = []
    for gi, g in enumerate(gold_n):
        for gj, gen in enumerate(gen_n):
            if len(g) < 6 or len(gen) < 6:
                continue
            tsr = fuzz.token_sort_ratio(g, gen)
            pr = fuzz.partial_ratio(g, gen)
            # 强子串包含（避免短词碰撞：要求较长 + 高词重叠）
            contain = False
            if (g in gen or gen in g) and min(len(g), len(gen)) >= 18:
                gw, genw = set(g.split()), set(gen.split())
                if len(gw & genw) / max(1, min(len(gw), len(genw))) >= 0.7:
                    contain = True
            if tsr >= hard_thr:
                scores.append((tsr, gi, gj))
            elif contain:
                scores.append((max(pr, hard_thr), gi, gj))
    scores.sort(key=lambda x: -x[0])
    used_g, used_j = set(), set()
    matched = 0.0
    pairs = []
    for s, gi, gj in scores:
        if gi in used_g or gj in used_j:
            continue
        used_g.add(gi); used_j.add(gj); matched += 1.0
        pairs.append({"gold": gold_titles[gi], "generated": generated_titles[gj], "score": round(s, 1)})
    return matched, pairs


def prf(matched, n_gold, n_gen):
    p = matched / n_gen if n_gen else 0.0
    r = matched / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run> dir with generated/*.md")
    ap.add_argument("--raw", required=True, help="benchmark jsonl with raw gold")
    args = ap.parse_args()

    raw = {}
    with open(args.raw) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                raw[d["paper_id"]] = d

    gen_dir = Path(args.run) / "generated"
    rows = []
    agg = {"old": [0, 0, 0], "newclean": [0, 0, 0], "newboth": [0, 0, 0]}
    cnt = 0
    for md in sorted(gen_dir.glob("*.md")):
        pid = md.stem
        if pid not in raw:
            continue
        text = md.read_text(encoding="utf-8")
        gen = extract_generated_citations(text)
        raw_gold = raw[pid]["gold_citation_titles"]

        old_gold = [OLD_clean(t) for t in raw_gold]
        new_gold = [clean_gold_title_new(t) for t in raw_gold]
        new_gold = [g for g in new_gold if len(g) >= 8]

        # OLD clean + OLD match
        m0, _ = OLD_match(old_gold, gen)
        p0, r0, f0 = prf(m0, len(old_gold), len(gen))
        # NEW clean + OLD match
        m1, _ = OLD_match(new_gold, gen)
        p1, r1, f1 = prf(m1, len(new_gold), len(gen))
        # NEW clean + NEW match
        m2, _ = match_citations_new(new_gold, gen)
        p2, r2, f2 = prf(m2, len(new_gold), len(gen))

        cnt += 1
        for k, (p, r, fv) in zip(("old", "newclean", "newboth"), ((p0, r0, f0), (p1, r1, f1), (p2, r2, f2))):
            agg[k][0] += p; agg[k][1] += r; agg[k][2] += fv
        rows.append((pid, len(new_gold), len(gen), f0, f1, f2))

    print(f"{'paper':14} {'gold':>4} {'gen':>4} {'F1_old':>7} {'F1_newclean':>11} {'F1_newboth':>10}")
    for pid, ng, ngen, f0, f1, f2 in rows:
        print(f"{pid:14} {ng:>4} {ngen:>4} {f0:>7.3f} {f1:>11.3f} {f2:>10.3f}")
    print("-" * 60)
    for k in ("old", "newclean", "newboth"):
        p, r, fv = (x / cnt for x in agg[k])
        print(f"{k:10}  P={p:.3f}  R={r:.3f}  F1={fv:.3f}")


if __name__ == "__main__":
    main()
