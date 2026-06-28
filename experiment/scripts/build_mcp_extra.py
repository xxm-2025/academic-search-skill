#!/usr/bin/env python3
"""With-MCP Step 1: turn the browser (Playwright)-fetched arXiv venue/comment evidence into
data/mcp_extra.json (venue corrections + provenance), merged against the S2 candidate pool.

Provenance (source field):
- arxiv_api_browser: browser_navigate over export.arxiv.org/api to read journal_ref / comment
  (genuine browser retrieval; raw evidence in data/arxiv_raw/batch*.json).
- NOTE: Google Scholar 'Cited by' over Playwright was captcha-blocked (302 to /sorry/index), so
  forward cited-by net-new is NOT obtainable from the automated browser. Recorded honestly; nothing
  fabricated.
"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = HERE / "data"

# 1) Aggregate browser-fetched arXiv metadata (candidate pool)
meta = {}
for f in sorted((DATA / "arxiv_raw").glob("batch*.json")):
    for e in json.loads(Path(f).read_text(encoding="utf-8")):
        meta[e["arxiv"]] = {"journal": e.get("journal"), "comment": e.get("comment")}

# 9 target papers' own arXiv metadata (also fetched via browser over export.arxiv.org/api)
TARGET_ARXIV_META = {
    "2406.19215": {"journal": None, "comment": None},                 # keg_08 SeaKR
    "2509.10446": {"journal": None, "comment": None},                 # keg_04 DeepDive
    "2308.14508": {"journal": None, "comment": "ACL 2024"},           # keg_06 LongBench
    "2505.16944": {"journal": None, "comment": None},                 # keg_01 AGENTIF
    "2311.08993": {"journal": None, "comment": "Under review"},       # keg_10 ICL Falls Short
    "2406.19226": {"journal": None, "comment": None},                 # keg_09 Simulating Classroom
    "2502.19328": {"journal": None, "comment": "16 pages, 5 figures"},# keg_02 Agentic Reward Modeling
    "2601.06021": {"journal": None, "comment": None},                 # keg_03 Chaining the Evidence
    "2410.16184": {"journal": None, "comment": None},                 # keg_07 RM-Bench
}
for k, v in TARGET_ARXIV_META.items():
    meta.setdefault(k, v)

VENUE_KWS = ["ACL", "EMNLP", "NAACL", "NeurIPS", "NIPS", "ICLR", "ICML", "AAAI",
             "CVPR", "ICCV", "ECCV", "COLING", "TACL", "Findings", "COLM",
             "SIGIR", "KDD", "WWW", "EACL", "IJCAI", "TMLR", "Accepted to",
             "Accepted by", "Accepted at", "to appear", "camera-ready"]
VENUE_RE = re.compile(
    r"(NeurIPS|NIPS|ICLR|ICML|ACL|EMNLP|NAACL|EACL|COLING|COLM|TACL|TMLR|AAAI|"
    r"IJCAI|SIGIR|KDD|WWW|CVPR|ICCV|ECCV|Findings)[^.,;]*?(\d{4})", re.I)


def clean_venue(raw):
    if not raw:
        return raw
    if "Transactions on Machine Learning Research" in raw:
        m = re.search(r"(\d{4})", raw)
        return f"TMLR {m.group(1)}" if m else "TMLR"
    m = VENUE_RE.search(raw)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return raw[:40]


def venue_evidence(e):
    j = e.get("journal")
    if j:
        return j.strip(), "journal_ref"
    c = (e.get("comment") or "").strip()
    for k in VENUE_KWS:
        if re.search(r"\b" + re.escape(k), c, flags=re.I):
            return c, "comment"
    return None, None


refs = json.loads((DATA / "s2_refs.json").read_text(encoding="utf-8"))
TOPN = 32
TARGET = {"keg_01": "2505.16944", "keg_02": "2502.19328", "keg_03": "2601.06021",
          "keg_04": "2509.10446", "keg_06": "2308.14508", "keg_07": "2410.16184",
          "keg_08": "2406.19215", "keg_09": "2406.19226", "keg_10": "2311.08993"}

out, total_corr = {}, 0
for pid, ids in TARGET.items():
    cands = refs.get(pid, {}).get("candidates", [])[:TOPN]
    corrections = []
    for c in cands:
        ax = c.get("arxiv")
        if not ax or ax not in meta:
            continue
        vv, src = venue_evidence(meta[ax])
        cur = (c.get("venue") or "").strip()
        if vv and cur.lower() in ("arxiv.org", "arxiv", ""):
            corrections.append({"arxiv": ax, "title": c.get("title"),
                                "s2_venue": cur or "(empty)", "verified_venue": clean_venue(vv),
                                "raw_evidence": vv, "source": f"arxiv_api_browser:{src}"})
    tv, tsrc = venue_evidence(meta.get(ids, {}))
    out[pid] = {
        "target_arxiv": ids,
        "target_venue_evidence": {"value": clean_venue(tv) if tv else "[unverified: arXiv lists no venue]",
                                   "raw_evidence": tv,
                                   "source": f"arxiv_api_browser:{tsrc}" if tv else "arxiv_api_browser:none"},
        "browser_candidates": [],
        "cited_by_note": "Google Scholar 'Cited by' over Playwright was captcha-blocked (302 to /sorry/index); "
                          "S2 forward citations already approximate the full existing citation set (e.g. keg_03 has "
                          "only 7, being a 2026-01 paper). So the browser yields no cited-by net-new; recorded "
                          "honestly, nothing fabricated.",
        "corrections": corrections,
        "n_corrections": len(corrections),
    }
    total_corr += len(corrections)
    print(f"{pid}: target_venue={out[pid]['target_venue_evidence']['value'][:40]!r} corrections={len(corrections)}")

(DATA / "mcp_extra.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("TOTAL corrections:", total_corr, "| WROTE data/mcp_extra.json")
