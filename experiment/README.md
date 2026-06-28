# related-work-mcp-study

Does a **Playwright browser MCP** make the `academic-search` skill write better Related Work?
We compare **no-MCP vs with-MCP vs the original (gold)** on 9 KEG papers, holding everything else
fixed (same skill, same model `glm-5.1`, same Semantic Scholar candidate pool, same temperature).

## TL;DR

**On the task of writing Related Work, the Playwright browser layer was not worth it this round.**

Writing good Related Work needs two things the browser could in theory supply — **more complete
citations** and **more accurate paper metadata**. Both paths failed in practice:

1. **More citations → blocked.** The valuable move is Google Scholar "Cited by" (forward citations,
   especially for brand-new papers). But `browser_navigate` to `scholar.google.com` is immediately
   flagged as a bot and 302-redirected to a captcha (`google.com/sorry/index`). The automated
   browser **gets zero**. (And even if it worked, a 2026-01 paper like keg_03 only has ~7 citations
   in existence, so the pool to add is tiny.)
2. **More accurate metadata → obtained but useless.** Via the arXiv API (over the browser) we did
   verify **11 real venues** (e.g. correcting "arXiv.org" → "NeurIPS 2025"). But a Related Work
   prose cites as `(Author, year)` and **never prints the venue**, so all 11 corrections landed in
   **0 places** in the actual text.

Net effect: same candidate pool → **citation selection unchanged**, **gold-overlap 86→86 (no
change)**, venue corrections **0/11 surfaced in prose**. So here Playwright is a **verification /
fallback tool, not a recall tool**. Full numbers and the verdict: [`comparison.md`](comparison.md).

> This refines the earlier hypothesis ("MCP helps recall on the newest papers"): for the newest
> papers the ceiling is *how many times they've actually been cited*, and for RW writing venue
> verification *doesn't reach the prose* — both push the browser's marginal value very low, and on
> top of that Google Scholar blocks automation.

## What to read (in order)

1. [`comparison.md`](comparison.md) — three-way comparison + the "is the browser worth it" verdict.
2. [`generated/rw_withmcp_glm51.md`](generated/rw_withmcp_glm51.md) — the 9 with-MCP drafts, each vs the original.
3. [`generated/rw_nomcp_glm51.md`](generated/rw_nomcp_glm51.md) — the no-MCP baseline (diff target).
4. [`benchmark/keg_gold_style.md`](benchmark/keg_gold_style.md) — the KEG gold style + K1–K8 checklist.

## Layout

```
related-work-mcp-study/
├── README.md                       <- you are here
├── comparison.md                   <- three-way comparison + verdict
├── generated/
│   ├── rw_nomcp_glm51.md           9 papers, no-MCP (S2 only) vs gold
│   └── rw_withmcp_glm51.md         9 papers, with-MCP (S2 + browser) vs gold
├── benchmark/
│   ├── keg_ground_truth.md         9 original Related Work sections (gold)
│   ├── keg_gold_style.md           KEG gold style + K1–K8 checklist
│   └── keg_cases.json              extracted cases (title / abstract / gold RW)
└── scripts/
    ├── retrieve_s2.py              S2 bidirectional citation expansion
    ├── gen_nomcp.py                no-MCP generation
    ├── gen_withmcp.py              with-MCP generation (S2 + browser venue verification)
    ├── build_mcp_extra.py          browser evidence -> data/mcp_extra.json
    ├── compare.py                  three-way comparison -> data/compare_metrics.json
    ├── extract_keg.py              KEG PDF -> benchmark/keg_cases.json (one-off)
    ├── mcp_config.json             Playwright MCP config (tuned for academic search)
    └── data/
        ├── s2_refs.json            S2 candidate pool (9 papers)
        ├── mcp_extra.json          browser venue verification + Scholar-blocked note
        ├── compare_metrics.json    comparison metrics
        └── arxiv_raw/batch{1..5}.json   raw arXiv-API evidence fetched via browser
```

## Reproduce

```bash
# needs eval/related_work_bench/.env (LLM_API_KEY + S2_API_KEY); run from scripts/
cd scripts
python3 retrieve_s2.py      # (1) S2 candidates -> data/s2_refs.json (rate-limited, ~16 min; cached)
python3 gen_nomcp.py        # (2) no-MCP -> generated/rw_nomcp_glm51.md
# (3) Step 1 browser evidence: in a Playwright-MCP session, browser_navigate over
#     export.arxiv.org/api, save to data/arxiv_raw/batch*.json, then:
python3 build_mcp_extra.py  # -> data/mcp_extra.json (venue verification + Scholar-blocked note)
python3 gen_withmcp.py      # (4) with-MCP -> generated/rw_withmcp_glm51.md
python3 compare.py          # (5) -> data/compare_metrics.json
```

## Notes / honesty

- The "browser layer" here = **arXiv official metadata fetched via `browser_navigate`** (genuine
  browser retrieval; raw evidence in `scripts/data/arxiv_raw/`). Google Scholar Cited-by is
  captcha-blocked and **was not faked with WebSearch** — recorded as such in `data/mcp_extra.json`.
- Not done yet: skill-change benchmark regression (rerun `results/`); A1/A2 behaviour metrics
  (tool-call distribution / turns / tokens / wall-clock) under MCP.
