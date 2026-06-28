# Comparison: no-MCP vs with-MCP vs original (gold)

Same skill (`write-related-work.md`), same model (glm-5.1), same S2 candidate pool (top 32), same
temperature 0.3, concurrency 3. **The only variable = whether the Playwright browser layer is added.**
Data: `scripts/data/compare_metrics.json` (from `compare.py`) + `scripts/data/mcp_extra.json` (browser evidence).

---

## 0. Does the browser actually help write Related Work? (both paths failed)

Writing good Related Work needs two things — **more complete citations** and **more accurate paper
info**. The browser could in theory supply both. In practice both were dead ends:

**(A) "More citations" — blocked by captcha.**
- "Cited by" = the *which newer papers cite this one* list on Google Scholar (forward citations).
- It's most useful for the **newest papers**: e.g. keg_03 is a Jan-2026 paper; normal retrieval
  (Semantic Scholar) finds only 7 papers citing it. In theory Scholar "Cited by" could surface a
  few more recent ones to add to the pool.
- **But**: opening `scholar.google.com` via `browser_navigate` is instantly flagged as a bot and
  302-redirected to a captcha page (URL becomes `google.com/sorry/index`). An automated browser
  can't solve the captcha → **zero citations obtained.** (Most valuable, but walled off.)

**(B) "Verify venues" — obtainable, but useless here.**
- "venue" = where a paper was published (NeurIPS 2025, ACL 2024…). In Semantic Scholar many
  candidates only say the generic "arXiv.org".
- This path works: from the official arXiv API (over the browser) we got **11 real venue
  corrections** (e.g. "arXiv.org" → "NeurIPS 2025").
- **But**: Related Work prose cites as `(Zhou et al., 2023)` — **author + year only, never the
  venue.** So after feeding the model those 11 corrections, **none appear in the prose** (prose
  doesn't print venues) → accurate info, but no visible effect on the article. ("Doesn't reach the prose.")

**One line: the citation path is walled off by captcha; the venue path that does work is useless for
the prose. So the browser layer's net gain this round ≈ 0.**

---

## 1. What the browser layer actually returned

| Goal | Channel | Result |
|---|---|---|
| Google Scholar "Cited by" (forward-citation net-new for new papers) | `browser_navigate` scholar.google.com | ❌ captcha-walled: 302 to `/sorry/index`; **0 net-new** |
| Verify / correct venue | `browser_navigate` → `export.arxiv.org/api`, parse `journal_ref`/`comment` | ✅ **11 real venue corrections** over 6/9 papers |

**The 11 browser venue corrections** (S2 said `arXiv.org`/empty → arXiv metadata verified):

| paper | cand arXiv | S2 venue | verified venue | source |
|---|---|---|---|---|
| keg_02 | 2310.03716 | arXiv.org | COLM 2024 | arxiv comment |
| keg_03 | 2505.10978 | arXiv.org | NeurIPS 2025 | arxiv comment |
| keg_04 | 2506.01062 | arXiv.org | ICLR 2026 | arxiv comment |
| keg_04 | 2504.21776 | arXiv.org | NeurIPS 2025 | arxiv comment |
| keg_04 | 2503.19470 | arXiv.org | NeurIPS 2025 | arxiv comment |
| keg_06 | 2206.04615 | arXiv.org | TMLR 2022 | arxiv journal_ref |
| keg_07 | 2404.04475 | arXiv.org | COLM 2024 | arxiv comment |
| keg_07 | 2310.03716 | arXiv.org | COLM 2024 | arxiv comment |
| keg_07 | 2206.04615 | arXiv.org | TMLR 2022 | arxiv journal_ref |
| keg_09 | 2404.06711 | (empty) | AAAI 2025 (workshop) | arxiv comment |
| keg_09 | 2310.02124 | arXiv.org | ACL 2024 | arxiv comment |

> Limitation: arXiv `comment`/`journal_ref` are author-filled on a given version, and **v1 often
> predates acceptance**. So of the 9 target papers themselves, only keg_06 ("ACL 2024") and keg_10
> ("Under review") could be venue-verified from arXiv; the other 7 are unverified there. That gap is
> exactly what Scholar could fill — and Scholar is walled off.

---

## 2. Per-paper numbers

| id | cites no→yes | gold overlap* no→yes | browser venue corrections | corrected venue **reached prose?** | cite-set Jaccard | prose len no/yes |
|---|---|---|---|---|---|---|
| keg_01 | 19→20 | 0→0 | 0 | — | 0.95 | 3796/3048 |
| keg_02 | 24→24 | 16→16 | 1 | no | 0.85 | 3890/3397 |
| keg_03 | 18→18 | 9→9 | 1 | no | 1.00 | 5921/3733 |
| keg_04 | 17→24 | 6→6 | 3 | no | 0.71 | 3613/3932 |
| keg_06 | 24→25 | 12→13 | 1 | no | 0.96 | 2447/3428 |
| keg_07 | 18→24 | 9→12 | 3 | no | 0.68 | 2637/3450 |
| keg_08 | 24→22 | 16→13 | 0 | — | 0.70 | 3354/5798 |
| keg_09 | 21→21 | 8→8 | 2 | no | 1.00 | 3593/3370 |
| keg_10 | 20→19 | 10→9 | 0 | — | 0.95 | 5910/7551 |
| **total** | **185→197** | **86→86** | **11** | **0/11** | mean 0.87 | — |

\* "gold overlap" = intersection of the draft's `(surname, year)` with surnames appearing in the gold
Related Work text. **Approximate only**: gold sections that use numeric citations `[37]` (e.g. keg_01)
expose almost no surnames → shown as 0. Use this column only to see whether no vs yes *changed*,
not as an absolute.

---

## 3. Three conclusions

**(1) No citation net-gain — because the browser added no new candidates.**
With-MCP and no-MCP use the **same S2 candidate pool** (Scholar walled → 0 new papers). The 185→197
bump and the lower Jaccard on keg_04/keg_07 (0.68–0.71) are **not** the browser: the extra cites in
keg_04/keg_07 (Press 2022 self-ask, Schick 2023 Toolformer, Nakano 2021 WebGPT…) were **all already
in the S2 pool**; it's just temp=0.3 run-to-run variance picking a slightly larger subset.
→ **gold overlap total 86→86, zero change.**

**(2) Venue corrections are real but don't land — RW prose never renders venues.**
All 11 corrections were injected, yet **0** appear in the drafts ("reached prose?" all *no*), because
the skill cites as `(author, year)` and prose simply doesn't print venues. So fixing "arXiv.org →
NeurIPS 2025" has **no observable output** for the RW-writing task. (The 1–2 incidental venue strings
in the prose are mentions of the target paper / LongBench v2, not from a correction.)

**(3) The theoretically most valuable part (Scholar Cited-by) is unreachable.**
Expectation was "browser adds forward citations for new papers like keg_03/04/09." Both ends fail:
Scholar is captcha-walled (0 cited-by), and even if reachable, keg_03 (2026-01) has only ~7 citations
in existence — the addable pool is tiny. This **confirms** the report's judgment that MCP is a
fallback/verification tool, with a new engineering reality on top: **Scholar blocks automation.**

---

## 4. Verdict — worth it?

**For "writing Related Work with this skill," the Playwright browser layer this round was not worth it.**

- It **did not change citation selection** (same pool), **did not change gold overlap** (86→86), and
  its venue corrections **don't land in prose** (0/11). The only stable output (11 venue checks) is
  invisible to author-year RW. The part that could add forward citations (Google Scholar Cited-by) is
  **captcha-walled**.
- Cost side: with-MCP spent extra effort on browser evidence (5 batched arXiv-API fetches + parsing)
  for **0** observable improvement in the text.

**When it would be worth it:**
1. The task **explicitly prints venue/year** (reference lists, survey tables) — then venue
   verification lands;
2. There's an **automatable** forward-citation source (S2 Graph API citations / OpenAlex / OpenReview)
   replacing the walled Scholar — but S2 already covers those, so net-new stays limited;
3. The target paper is **old enough / cited enough** with a real gap in S2 forward recall — none of
   the 9 papers here qualify.

> Bottom line: for the newest papers the "add forward citations" ceiling is their actual citation
> count; for RW writing, venue verification doesn't reach the prose. Both squeeze the browser's
> marginal value very low — Playwright here is a **verification/fallback tool, not a recall tool**,
> consistent with the original report, and this round it also hit the Scholar anti-bot wall.

---

## 5. Structure conformance (K1–K8, no vs yes basically identical)

Structure is decided by the skill/prompt, not the browser, so the two versions show no real K1–K8
difference. The only rule the browser even touches is **K8** (citations real, IDs/venues accurate):
candidate metadata got more accurate (11 fixes), but since RW prose doesn't render venues, K8 shows
no visible prose-level improvement. Full K1–K8 checklist: [`benchmark/keg_gold_style.md`](benchmark/keg_gold_style.md).

## 6. Reproduce

```bash
cd scripts
python3 build_mcp_extra.py   # browser evidence (arXiv batches) -> data/mcp_extra.json
python3 gen_withmcp.py       # with-MCP generation -> generated/rw_withmcp_glm51.md
python3 compare.py           # three-way comparison -> data/compare_metrics.json
```
Raw browser evidence: `scripts/data/arxiv_raw/batch{1..5}.json` (arXiv API fetched via `browser_navigate`).
