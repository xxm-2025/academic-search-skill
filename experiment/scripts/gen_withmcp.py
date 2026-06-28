#!/usr/bin/env python3
"""With-MCP: skill + S2 bidirectional retrieval + a Playwright browser layer (arXiv venue
verification) -> glm-5.1 writes the Related Work.

Only difference vs gen_nomcp.py: inject the browser-VERIFIED venues from data/mcp_extra.json,
tag candidates [s2] / [s2 + browser-verified venue], and ask the model to prefer verified venues.
Everything else (model/temp/concurrency/skill/top-N) is identical, so outputs diff cleanly.

What the browser layer got, and why there is no cited-by net-new: see data/mcp_extra.json
cited_by_note (Google Scholar 'Cited by' was captcha-blocked under Playwright; recorded honestly,
nothing fabricated)."""
import os, json, time, urllib.request, concurrent.futures as cf
from pathlib import Path
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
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
EXTRA = json.loads((DATA / "mcp_extra.json").read_text(encoding="utf-8"))

SYS = ("You are an academic writing assistant drafting a paper's Related Work section. "
       "Strictly follow the skill guide below.\n\n===== SKILL: write-related-work.md =====\n"
       + SKILL + "\n===== END SKILL =====\n"
       "Output ONLY the Related Work section in academic English. No preamble, no meta-commentary.")


def verified_map(pid):
    return {c["arxiv"]: c["verified_venue"] for c in EXTRA.get(pid, {}).get("corrections", [])}


def fmt_cands(cands, vmap):
    lines, n_browser = [], 0
    for i, c in enumerate(cands[:TOPN], 1):
        au = c.get("authors") or "Unknown"
        first = au.split(",")[0].strip() or "Unknown"
        cite = f"{first} et al., {c.get('year')}" if c.get("year") else first
        ax = c.get("arxiv")
        if ax and ax in vmap:
            v = vmap[ax]; tag = "[s2 + browser-verified venue]"; n_browser += 1
        else:
            v = c.get("venue") or ("arXiv:" + ax if ax else ""); tag = "[s2]"
        lines.append(f"[{i}] {tag} ({cite}) {c.get('title')}. {v} (cited {c.get('cites')})")
    return "\n".join(lines), n_browser


def user_prompt(c, cands, vmap):
    pool, _ = fmt_cands(cands, vmap)
    pool = pool if cands else "(retrieval returned no candidates)"
    return (f"Paper title: {c['title']}\n\n"
            f"Paper context (abstract + introduction excerpt):\n{c['method_context'][:3000]}\n\n"
            "Below are REAL candidate papers. Each is tagged with its provenance:\n"
            "  [s2] = retrieved via Semantic Scholar bidirectional citation expansion;\n"
            "  [s2 + browser-verified venue] = same candidate, but its publication venue was VERIFIED "
            "via a Playwright browser pass over the official arXiv metadata (journal_ref / comment).\n"
            "Write the Related Work section GROUNDED ONLY on these candidates — cite as "
            "(First-author et al., year). When you mention or rely on a venue, PREFER the browser-verified "
            "venue over the generic 'arXiv.org' label. Do NOT invent or add any paper not in this list.\n\n"
            f"===== RETRIEVED CANDIDATES =====\n{pool}\n===== END CANDIDATES =====")


def call(c, cands, vmap, tries=4):
    body = json.dumps({"model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": user_prompt(c, cands, vmap)}],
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
    vmap = verified_map(pid)
    _, n_browser = fmt_cands(cands, vmap)
    res = call(c, cands, vmap)
    res.update({"pid": pid, "n_cand": len(cands[:TOPN]), "n_refs": r.get("n_refs"),
                "n_cits": r.get("n_cits"), "s2_ok": r.get("ok"), "n_browser": n_browser})
    print(f"[done] {pid} finish={res['finish']} {res['secs']}s gen={len(res['gen'])} "
          f"S2={len(cands[:TOPN])} browser_verified={n_browser}")
    return res


def main():
    pids = list(CASES.keys())
    results = {}
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(one, pids):
            results[res["pid"]] = res

    fence = "`" * 3
    L = ["# KEG 9 papers — glm-5.1 Related Work [WITH MCP: skill + S2 retrieval + Playwright browser layer] vs Ground Truth", "",
         f"> model `{MODEL}` | max_tokens={MAX_TOKENS} temp={TEMP} | concurrency 3 | skill injected: write-related-work.md",
         "> Condition: on top of the no-MCP baseline (S2 bidirectional expansion, top 32), add a **Playwright browser layer**:",
         ">   use `browser_navigate` over export.arxiv.org/api to fetch candidates' journal_ref/comment, **verify & correct venues**,",
         ">   inject them and ask the model to prefer verified venues.",
         "> WARNING: Google Scholar 'Cited by' was captcha-blocked under Playwright (302 to /sorry/index); no forward cited-by net-new (recorded honestly in data/mcp_extra.json).", ""]
    for pid in pids:
        c = CASES[pid]; r = results[pid]
        L += ["---", "", f"## {pid} — {c['title']}", f"`{VENUE.get(pid,'')}`", "",
              f"- finish=`{r['finish']}` | {r['secs']}s | gen={len(r['gen'])} chars | "
              f"S2 candidates={r['n_cand']} | browser-verified={r['n_browser']} (venue)"
              + ("" if r.get("s2_ok") else " | WARN: S2 retrieval failed")
              + (f" | ERR={r['err']}" if r.get("err") else ""), "",
              "### glm-5.1 WITH-MCP generation (S2 + browser)", "",
              r["gen"].strip() or "*(generation failed)*", "",
              "<details><summary>Ground Truth (original Related Work)</summary>", "",
              fence + "text", c["original_related_work"][:4000], fence, "</details>", ""]
    out = STUDY / "generated" / "rw_withmcp_glm51.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
