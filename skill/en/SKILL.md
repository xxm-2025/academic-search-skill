---
name: academic-search
description: "Academic literature research workflow. Four steps: collect → bidirectional citation expansion → screen → classify, with mandatory fetch-verification of every paper link and arXiv ID. Trigger: find papers / literature research / related work / literature search / citation expansion / expand from this paper / help me find work on X / gap analysis / fill in missing references / what references am I missing / find missing references. Do NOT trigger: generic web search / non-academic content / writing-only when the bibliography is already complete / PRISMA systematic review."
---

# Academic Search

## Composite Entry

When the user asks for several academic-writing actions at once, chain the sub-skills as needed:

| User intent | Execution order |
|---|---|
| Just find papers / literature research / produce a basic report | Run this skill |
| Find papers + download PDFs / classify locally | Run this skill → see [paper-download-classify.md](paper-download-classify.md) |
| Already have papers + draft a Related Work | See [write-related-work.md](write-related-work.md) |
| Find papers + download PDFs + draft a Related Work | Run this skill → [paper-download-classify.md](paper-download-classify.md) → [write-related-work.md](write-related-work.md) |
| Have a topic / core references + want to fill in missing citations | See [reference-gap-finder.md](reference-gap-finder.md) |
| Gap analysis + download + write Related Work | [reference-gap-finder.md](reference-gap-finder.md) → [paper-download-classify.md](paper-download-classify.md) → [write-related-work.md](write-related-work.md) |

Before starting a composite task, confirm in one sentence which steps will run; do not make the user choose repeatedly.
By default, write run artifacts to `research/<topic-slug>/` in the project root; never write into the skill directory.

## Workflow

### Step 1 — Collect seed papers

- Google + `arxiv` keyword search with **multi-round query rewriting** (≥2 rounds; show the rewrite chain and the intent of each round)
- Restrict to top-venue sites with `site:`: `openreview.net` / `aclanthology.org` / `proceedings.mlr.press` / `proceedings.neurips.cc`
- Link priority: OpenReview forum > official proceedings > arxiv.org/abs/ID > conference virtual pages (if an OpenReview link exists, do not give only the arxiv link)

### Step 2 — Citation expansion (bidirectional + dynamic hops)

For each seed paper, **by default do both directions**:

- **Backward** (trace origins): read the seed's Introduction / Related Work → collect the papers it **cites**
- **Forward** (trace follow-ups): use Google Scholar "Cited by" / Semantic Scholar `citations` endpoint → find papers that **cite** the seed

> **Tool fallback strategy (static fetch first, browser as backstop)**: default to static fetch / WebSearch; only fall back to Playwright MCP (`browser_navigate` + `browser_snapshot`, clicking "Cited by" / paging) when ① fetch times out / 403 / anti-scraping, ② you need Google Scholar "Cited by" or forward citations, or ③ you need citation counts that only render via JS. If you can get it as text, don't take a full-page snapshot — save tokens.

**Switch to one direction only when the query explicitly asks**:

- "find the theoretical origins / predecessors of X" → backward only
- "find follow-ups / influence / latest progress of X" → forward only

#### Number of hops: stop dynamically by condition

Recursively expand from Hop 1, **check the stop signals after each round**, and stop when any one fires:

| Stop signal | Criterion |
|---|---|
| **Target count reached** | User wants N papers → current pool ≥ N and strongly-relevant share > 50% |
| **Marginal gain too low** | Strongly-relevant share among newly added papers this round < 30% (mostly "mentioned-in-passing" noise) |
| **Results saturated** | Overlap of this round's new papers with the existing set > 70% |
| **Hard cap** | Already expanded **3 rounds** (more tends to diverge; proceed to Step 3) |

**Example judgment**: user wants 15 papers + seed → Hop 1 backward+forward collects 25 → after denoising+dedup, 12 strongly relevant → continue Hop 2 → Hop 2 adds 8 but only 3 strongly relevant (<30%) → triggers marginal-gain stop → go to Step 3.

#### Internal tracking during expansion (not written to the final output by default)

During expansion, **internally** record for each paper:

- Source direction (backward / forward) and hop level — used for stop signals and dedup
- Relevance rating (strong / medium / weak) — used for Step 3 screening and ranking
- **Methodological relation** to the seed ("how it relates," not just "it relates"; e.g., Reflexion adds verbal feedback on top of ReAct's reason-act loop) — this one **does** appear in the final output

#### Evolution storylines (place at the top of the final output)

After expansion, compress into **3–5 evolution storylines** (e.g., reflection / planning / web / software / embodied), and put them as the TL;DR at the very top of the final output (see "Output Structure" below).

**Forbidden**: counting papers that "merely mention the seed in passing but are methodologically unrelated" as part of the expansion.

### Step 3 — Screening (four dimensions)

Each paper must cover:

| Dimension | How to judge |
|---|---|
| Relevance | Strongly / weakly relevant (give a reason) |
| Publication status | peer-reviewed / preprint / workshop / non-archival |
| Affiliation | top AI lab / corporate research / general university |
| Citation count | Actually look it up on Semantic Scholar or Google Scholar, **annotate `as of <date>, according to <source>`**; platforms differ |

**Do not guess citation counts from training knowledge.**

**Presentation**: fold **all four** dimensions into columns of the main paper table (main table = title + authors + date + link + four dimensions); **do not create a separate "four-dimension screening" table** (it would duplicate the main table). Relevance is also a main-table column (strong / weak + one-line reason).

### Step 4 — Classification output

- Default to a **matrix form**: columns = paper IDs, rows = classification dimensions
- Mark cross-category papers with **✓ primary** / **○ secondary**
- Do **not** mix the **method dimension** (training-based / training-free / prompting-only) and the **application-domain dimension** (web / code / embodied / science) on the same axis
- At least 4 categories, no more than 7
- For papers that span 3+ categories, **discuss separately** why they are hard to place in a single category

---

## Output Structure (presentation order after the workflow finishes)

Organize the final output of every query in this order:

1. **Evolution storylines / narrative lines** — 3–5 lines, TL;DR at the top so the reader sees the through-line first
2. **Main paper table** — all four Step 3 dimensions in columns (title + authors + date + link + status + affiliation + citation count + relevance)
3. **Classification matrices** — one each for the Step 4 method dimension + application-domain dimension
4. **(Optional) Core-contribution snapshot** — 2–3 sentences per paper; in writing scenarios ("write a related work") this can be merged into the main table's "relevance" column rather than forming its own section

---

## IRON Rules (violating any = fail)

### Rule 1 — Links must be real and reachable

Before giving any paper link, **actually fetch it once** to confirm HTTP 200 and that the page content matches the citation.

- Won't open / 404 / 403 / blank page → **do not write it out**
- Uncertain but kept → mark `[unverified]` and state where you searched
- **Do not guess/hand-construct links from URL patterns** (e.g., `neurips.cc/virtual/2025/poster/XXXXXX`)
- For the same paper, prefer the stable link (OpenReview > arxiv)

### Rule 2 — arXiv IDs must be verified

Whenever you give or cite an arXiv ID, **actually visit `https://arxiv.org/abs/<ID>`** to check that the title and authors match the citation.

- **On mismatch (ID points to a different paper) → proactively search for the real ID and provide the correction**
- Example: input `RLHF-V @ arxiv:2212.08073` → fetch reveals it is Constitutional AI → search out the real ID `2312.00849` → output a correction note
- **Do not judge an ID valid just because its structure is plausible**; a well-formed ID does not mean the citation is correct
- **Handling access failures** (arxiv / S2 timeout or 429): first try a mirror (`ar5iv.org` / arxiv HTML), then fall back to the Playwright browser to verify; only if still unobtainable, mark `[ID unverified]` and state which step you got stuck at. **Never silently skip and treat it as verified.**
