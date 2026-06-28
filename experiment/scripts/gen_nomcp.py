#!/usr/bin/env python3
"""No-MCP baseline: skill + Semantic Scholar bidirectional citation expansion (no browser)
-> glm-5.1 writes the Related Work, grounded ONLY on retrieved candidates.
Reads data/s2_refs.json + benchmark/keg_cases.json. Writes generated/rw_nomcp_glm51.md.
Concurrency 3 + retry backoff."""
import os, json, time, urllib.request, concurrent.futures as cf
from pathlib import Path
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent      # scripts/
STUDY = HERE.parent                          # study root
DATA = HERE / "data"
REPO = STUDY
while REPO != REPO.parent and not (REPO / "academic-search").exists():
    REPO = REPO.parent
load_dotenv(REPO / "eval" / "related_work_bench" / ".env")

API_KEY = os.environ["LLM_API_KEY"]
BASE = os.environ.get("LLM_BASE_URL")
MODEL = os.environ.get("LLM_MODEL_NAME", "glm-5.1")
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "12000"))
TEMP = float(os.environ.get("LLM_TEMPERATURE", "0.3"))
TOPN = 32

VENUE = {
    "keg_01": "arXiv:2505.16944 · NeurIPS 2025 D&B Spotlight", "keg_02": "arXiv:2502.19328 · ACL 2025",
    "keg_03": "arXiv:2601.06021 · ACL 2026", "keg_04": "arXiv:2509.10446 · THUDM preprint",
    "keg_06": "arXiv:2308.14508 · ACL 2024", "keg_07": "arXiv:2410.16184 · ICLR 2025 Oral",
    "keg_08": "arXiv:2406.19215 · ACL 2025", "keg_09": "arXiv:2406.19226 · NAACL 2025",
    "keg_10": "arXiv:2311.08993 · preprint",
}

SKILL = (REPO / "academic-search" / "write-related-work.md").read_text(encoding="utf-8")
CASES = {c["paper_id"]: c for c in
         json.loads((STUDY / "benchmark" / "keg_cases.json").read_text(encoding="utf-8")) if c["has_gold_rw"]}
REFS = json.loads((DATA / "s2_refs.json").read_text(encoding="utf-8"))

SYS = ("You are an academic writing assistant drafting a paper's Related Work section. "
       "Strictly follow the skill guide below.\n\n===== SKILL: write-related-work.md =====\n"
       + SKILL + "\n===== END SKILL =====\n"
       "Output ONLY the Related Work section in academic English. No preamble, no meta-commentary.")


def fmt_cands(cands):
    lines = []
    for i, c in enumerate(cands[:TOPN], 1):
        au = c.get("authors") or "Unknown"
        first = au.split(",")[0].strip() or "Unknown"
        cite = f"{first} et al., {c.get('year')}" if c.get("year") else first
        v = c.get("venue") or ("arXiv:" + c["arxiv"] if c.get("arxiv") else "")
        lines.append(f"[{i}] ({cite}) {c.get('title')}. {v} (cited {c.get('cites')})")
    return "\n".join(lines)


def user_prompt(c, cands):
    pool = fmt_cands(cands) if cands else "(retrieval returned no candidates)"
    return (f"Paper title: {c['title']}\n\n"
            f"Paper context (abstract + introduction excerpt):\n{c['method_context'][:3000]}\n\n"
            "Below are REAL candidate papers retrieved via Semantic Scholar bidirectional citation "
            "expansion (this paper's references + papers that cite it). Write the Related Work section "
            "GROUNDED ONLY on these candidates — cite as (First-author et al., year). "
            "Do NOT invent or add any paper not in this list.\n\n"
            f"===== RETRIEVED CANDIDATES =====\n{pool}\n===== END CANDIDATES =====")


def call(c, cands, tries=4):
    body = json.dumps({"model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": user_prompt(c, cands)}],
        "max_tokens": MAX_TOKENS, "temperature": TEMP}).encode()
    last = None
    for k in range(tries):
        req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=420) as r:
                d = json.load(r)
            ch = d["choices"][0]; gen = ch["message"].get("content") or ""
            if gen.strip():
                u = d.get("usage", {}); det = u.get("completion_tokens_details", {}) or {}
                return {"gen": gen, "finish": ch.get("finish_reason"),
                        "ct": u.get("completion_tokens"), "rt": det.get("reasoning_tokens"),
                        "secs": round(time.time()-t0, 1)}
            last = f"empty (finish={ch.get('finish_reason')})"
        except Exception as e:
            last = str(e)
        time.sleep(8 * (k + 1))
    return {"gen": "", "finish": "ERROR", "ct": None, "rt": None, "secs": 0, "err": last}


def one(pid):
    c = CASES[pid]; r = REFS.get(pid, {})
    cands = r.get("candidates", [])
    res = call(c, cands)
    res.update({"pid": pid, "n_cand": len(cands), "n_refs": r.get("n_refs"),
                "n_cits": r.get("n_cits"), "s2_ok": r.get("ok")})
    print(f"[done] {pid} finish={res['finish']} {res['secs']}s gen={len(res['gen'])} "
          f"cand={len(cands)} (refs={r.get('n_refs')},cits={r.get('n_cits')})")
    return res


def main():
    import sys
    arg_pids = [p for p in sys.argv[1:] if p in CASES]
    pids = arg_pids or list(CASES.keys())
    suffix = "_v2" if arg_pids else ""
    results = {}
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(one, pids):
            results[res["pid"]] = res

    fence = "`" * 3
    L = ["# KEG 9 papers — glm-5.1 Related Work [NO MCP: skill + S2 retrieval, no browser] vs Ground Truth", "",
         f"> model `{MODEL}` | max_tokens={MAX_TOKENS} temp={TEMP} | concurrency 3 | skill injected: write-related-work.md",
         "> Condition: candidates from **Semantic Scholar bidirectional citation expansion** (backward references + forward citations),",
         f">   injected with a 'cite ONLY listed papers' constraint (top {TOPN}); no Playwright browser.", ""]
    for pid in pids:
        c = CASES[pid]; r = results[pid]
        L += ["---", "", f"## {pid} — {c['title']}", f"`{VENUE.get(pid,'')}`", "",
              f"- finish=`{r['finish']}` | {r['secs']}s | gen={len(r['gen'])} chars | "
              f"S2 candidates={r['n_cand']} (refs={r['n_refs']} / cits={r['n_cits']})"
              + ("" if r.get("s2_ok") else " | WARN: S2 retrieval failed")
              + (f" | ERR={r['err']}" if r.get("err") else ""), "",
              "### glm-5.1 NO-MCP generation (S2-grounded)", "",
              r["gen"].strip() or "*(generation failed)*", "",
              "<details><summary>Ground Truth (original Related Work)</summary>", "",
              fence + "text", c["original_related_work"][:4000], fence, "</details>", ""]
    out = STUDY / "generated" / f"rw_nomcp_glm51{suffix}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
