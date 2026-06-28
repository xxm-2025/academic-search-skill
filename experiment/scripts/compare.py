#!/usr/bin/env python3
"""Step 3 three-way comparison: no-MCP vs with-MCP vs gold.
Parse both generated md files, extract (surname, year) citation sets, approximate gold overlap,
and measure adoption of browser venue verification. Writes data/compare_metrics.json."""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = HERE / "data"
GEN = STUDY / "generated"
NOMCP = (GEN / "rw_nomcp_glm51.md").read_text(encoding="utf-8")
MCP = (GEN / "rw_withmcp_glm51.md").read_text(encoding="utf-8")
CASES = {c["paper_id"]: c for c in
         json.loads((STUDY / "benchmark" / "keg_cases.json").read_text(encoding="utf-8")) if c["has_gold_rw"]}
EXTRA = json.loads((DATA / "mcp_extra.json").read_text(encoding="utf-8"))
PIDS = ["keg_01", "keg_02", "keg_03", "keg_04", "keg_06", "keg_07", "keg_08", "keg_09", "keg_10"]


def split_blocks(md):
    blocks = {}
    parts = re.split(r"\n## (keg_\d+) — ", md)
    for i in range(1, len(parts), 2):
        pid = parts[i]; body = parts[i+1]
        m = re.search(r"### glm-5\.1[^\n]*\n(.*?)\n<details>", body, flags=re.S)
        blocks[pid] = m.group(1).strip() if m else ""
    return blocks


NB, MB = split_blocks(NOMCP), split_blocks(MCP)
CITE_RE = re.compile(r"\(([^()]*?\b(?:19|20)\d{2}[a-z]?)\)")
NAMEYEAR_RE = re.compile(r"([A-Z][A-Za-z\u00C0-\u017F'’-]+)\s+et al\.,?\s*((?:19|20)\d{2})"
                         r"|([A-Z][A-Za-z\u00C0-\u017F'’-]+)\s+(?:and|&)\s+[A-Z][A-Za-z\u00C0-\u017F'’-]+,?\s*((?:19|20)\d{2})"
                         r"|([A-Z][A-Za-z\u00C0-\u017F'’-]+),?\s*((?:19|20)\d{2})")


def cite_set(gen):
    s = set()
    for chunk in CITE_RE.findall(gen):
        for sub in re.split(r"[;]", chunk):
            for m in NAMEYEAR_RE.finditer(sub):
                groups = [g for g in m.groups() if g]
                surname = year = None
                for g in groups:
                    if re.fullmatch(r"(?:19|20)\d{2}[a-z]?", g): year = g[:4]
                    elif g[0].isupper(): surname = g.lower()
                if surname and year:
                    s.add((surname, year))
    for m in re.finditer(r"([A-Z][A-Za-z\u00C0-\u017F'’-]+)\s+et al\.\s*\(((?:19|20)\d{2})", gen):
        s.add((m.group(1).lower(), m.group(2)))
    return s


def gold_surnames(gold):
    return {s.lower() for s in re.findall(r"\b([A-Z][a-z]{2,})\b", gold)}


out = {}
for pid in PIDS:
    ngen, mgen = NB.get(pid, ""), MB.get(pid, "")
    ncs, mcs = cite_set(ngen), cite_set(mgen)
    gsur = gold_surnames(CASES[pid]["original_related_work"])
    venue_used = sum(1 for c in EXTRA.get(pid, {}).get("corrections", [])
                     if c["verified_venue"].lower() in mgen.lower())
    out[pid] = {
        "title": CASES[pid]["title"],
        "nomcp_cites": len(ncs), "mcp_cites": len(mcs),
        "cite_jaccard": round(len(ncs & mcs)/max(1, len(ncs | mcs)), 2),
        "cites_only_nomcp": sorted(ncs - mcs), "cites_only_mcp": sorted(mcs - ncs),
        "nomcp_gold_overlap": sum(1 for s, _ in ncs if s in gsur),
        "mcp_gold_overlap": sum(1 for s, _ in mcs if s in gsur),
        "n_corrections": EXTRA[pid]["n_corrections"],
        "venue_str_adopted_in_prose": venue_used,
        "nomcp_len": len(ngen), "mcp_len": len(mgen),
    }
    print(f"{pid}: cites {len(ncs)}->{len(mcs)} jac={out[pid]['cite_jaccard']} "
          f"goldOL {out[pid]['nomcp_gold_overlap']}->{out[pid]['mcp_gold_overlap']} "
          f"corr={out[pid]['n_corrections']} venueUsed={venue_used}")

(DATA / "compare_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
tot = lambda k: sum(out[p][k] for p in PIDS)
print("--- totals --- nomcp_cites", tot("nomcp_cites"), "mcp_cites", tot("mcp_cites"),
      "| gold_overlap", tot("nomcp_gold_overlap"), "->", tot("mcp_gold_overlap"),
      "| corrections", tot("n_corrections"), "venue_adopted", tot("venue_str_adopted_in_prose"))
print("WROTE data/compare_metrics.json")
