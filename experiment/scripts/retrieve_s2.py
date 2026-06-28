#!/usr/bin/env python3
"""Retrieval step (no browser): Semantic Scholar bidirectional citation expansion for the 9 KEG
papers (backward references + forward citations). S2 rate-limits hard, so backoff + incremental
cache (one write per paper). Output: data/s2_refs.json."""
import os, json, time, urllib.request, urllib.error
from pathlib import Path
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = HERE / "data"
REPO = STUDY
while REPO != REPO.parent and not (REPO / "academic-search").exists():
    REPO = REPO.parent
load_dotenv(REPO / "eval" / "related_work_bench" / ".env")
KEY = os.environ["S2_API_KEY"]
OUT = DATA / "s2_refs.json"
CASES_JSON = STUDY / "benchmark" / "keg_cases.json"

ARXIV = {"keg_01": "2505.16944", "keg_02": "2502.19328", "keg_03": "2601.06021",
         "keg_04": "2509.10446", "keg_06": "2308.14508", "keg_07": "2410.16184",
         "keg_08": "2406.19215", "keg_09": "2406.19226", "keg_10": "2311.08993"}
TITLES = {c["paper_id"]: c["title"] for c in json.loads(CASES_JSON.read_text(encoding="utf-8"))}

PFIELDS = "title,year,venue,citationCount,referenceCount,externalIds"
NFIELDS = "title,year,venue,authors,citationCount,externalIds"


def get(url, tries=7):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"x-api-key": KEY})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"; wait = [8, 16, 30, 45, 60, 60, 60][min(k, 6)]
        except Exception as e:
            last = str(e); wait = 20
        print(f"    retry {k+1}/{tries} ({last}) sleep {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"give up: {last}")


def slim(p):
    if not p:
        return None
    au = ", ".join(a.get("name", "") for a in (p.get("authors") or [])[:4])
    ext = p.get("externalIds") or {}
    return {"title": p.get("title"), "year": p.get("year"), "venue": p.get("venue"),
            "authors": au, "cites": p.get("citationCount"),
            "arxiv": ext.get("ArXiv"), "doi": ext.get("DOI")}


def page(pid_url, key, limit=100, cap=200):
    out, off = [], 0
    while off < cap:
        d = get(f"{pid_url}?fields={NFIELDS}&limit={limit}&offset={off}")
        rows = d.get("data", [])
        for row in rows:
            s = slim(row.get(key))
            if s and s["title"]:
                out.append(s)
        if len(rows) < limit:
            break
        off += limit
        time.sleep(3)
    return out


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    cache = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for pid, aid in ARXIV.items():
        if pid in cache and cache[pid].get("ok"):
            print(f"[skip] {pid} cached ({len(cache[pid]['candidates'])} cand)")
            continue
        print(f"[fetch] {pid} arXiv:{aid} — {TITLES[pid][:45]}")
        rec = {"paper_id": pid, "arxiv": aid, "title": TITLES[pid]}
        try:
            base = f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{aid}"
            meta = get(f"{base}?fields={PFIELDS}"); time.sleep(3)
            refs = page(f"{base}/references", "citedPaper"); print(f"    refs(backward): {len(refs)}"); time.sleep(3)
            cits = page(f"{base}/citations", "citingPaper", cap=100); print(f"    cits(forward): {len(cits)}")
            seen, cand = set(), []
            for s in refs + sorted(cits, key=lambda x: -(x["cites"] or 0)):
                k = (s["title"] or "").lower().strip()
                if k and k not in seen:
                    seen.add(k); cand.append(s)
            rec.update({"ok": True, "s2_title": meta.get("title"),
                        "citationCount": meta.get("citationCount"), "referenceCount": meta.get("referenceCount"),
                        "n_refs": len(refs), "n_cits": len(cits), "candidates": cand})
        except Exception as e:
            rec.update({"ok": False, "err": str(e), "candidates": []})
            print(f"    !! FAILED {pid}: {e}")
        cache[pid] = rec
        OUT.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"    saved -> {OUT.name}"); time.sleep(3)
    ok = sum(1 for v in cache.values() if v.get("ok"))
    print(f"\nDONE {ok}/{len(ARXIV)} ok")


if __name__ == "__main__":
    main()
