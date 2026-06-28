# Reference Gap Finder

Starting from the user's existing topic / core references, mine missing papers along the citation network and output them as a Mini-Survey.

Difference from SKILL.md: SKILL.md researches from scratch and outputs a main table + matrix. This file fills in gaps and outputs a categorized summary.

## When to use

- User already has a topic/abstract and wants to fill in citations
- User gives 2–5 core references and wants to expand along the citation network
- User has a half-written draft and wants to check citation completeness
- Trigger words: gap analysis / fill in missing references / find missing references / what am I missing

## Step 1 — Gauge the input volume and parse it

First judge how much information the user gave, and take different paths:

| Input volume | Criterion | Handling |
|---|---|---|
| Light | Only a topic/abstract or a few references | Extract key concepts → broad search expansion |
| Heavy | Has a draft / an existing citation list (≥10 papers) | Read all existing citations, identify weak sub-directions → targeted gap-filling |

In heavy mode, do not compress the existing references into a few seeds; instead mark them all as "covered," and search only the weakly-covered sub-directions.

## Step 2 — Search: citation-graph expansion as the main recall engine

The goal of gap-filling is to recover references the author is **likely to cite but may currently be missing**. Such references are often contemporaneous competitors / specific foundations / niche works; keyword search tends to return only the most popular representative work of each direction and rarely covers them — they hide more in the references of "neighbor papers." So here **citation-graph expansion is primary, keyword search is secondary**.

> For backward / forward expansion, dynamic hops, and stop signals, **use the general approach in SKILL.md Step 2 directly**. This section only adds the three things specific to gap-filling: **how to choose anchors, how to rank priority, and quotas**.

### 2a. List the search plan first (show it to the user)

Split into 2–4 sub-directions by key concept, and set an **anchor (anchor paper)** for each sub-direction.

### 2b. Choose anchors — by input scenario (matching Step 1)

- **Heavy input** (user gave a citation list / draft): pick anchors directly from the user's **existing references**, choosing the one most relevant to each weak sub-direction; usually no further keyword search needed.
- **Light input** (only a topic/abstract or a few references): do 1–2 `search_papers` with **exact technical/method names**, and pick **2–3 anchors**, preferring **the most recent direct competitors** (same problem / same method family, recent year). Reason: a recent competitor's references naturally cover both the foundational classics + contemporaneous peers, giving the highest overlap with the target's citations; the references of purely high-citation old classics skew old and miss the target's contemporaneous citations.

Note each anchor's `paper_id`; you'll need it next.

### 2c. Expansion (the main recall engine)

For **each** anchor, do backward references + forward citations per SKILL.md Step 2 (`get_paper_references` / `get_paper_citations`), merge all into the **candidate pool**, and **record which anchors each candidate was hit by** (co-citation count, used for Step 3 ranking).

**Quota**: the number of citation-expansion calls (references + citations) should be **≥** the number of keyword searches — keyword search alone usually under-recalls.

### 2d. Dedup + self-check

Dedup the candidate pool by normalized title, marking "covered" / "newly found." Before wrapping up, self-check:

- Does each sub-direction have **at least 1 anchor** that went through references + citations expansion? If not → go back to 2c.
- Are all three types present: foundational work / latest progress / direct competitors? If any are missing, go back to the corresponding direction.

## Step 3 — Output: Mini-Survey

**Strictly no bare paper list.** Organize by sub-direction; each sub-direction contains:

1. **Sub-direction title** (e.g., `### Adaptive RAG`)
2. **2–3 sentences of through-line overview** (reflecting temporal and methodological evolution)
3. **Paper list**, each formatted: `- 🔴/🟡/⚪ **Title** (Year, Venue): one-line contribution`
4. **Connection to the user's research** (one sentence)

**Priority = co-citation count first, relevance second.** Co-citation count = how **many distinct anchors'** references/citations lists hit this candidate (recorded in Step 2c). Co-cited by multiple anchors = the consensus core of the field, most likely exactly what the author will cite:

- 🔴 Must cite: **co-cited by ≥2 anchors** (field foundation / direct competitor / method source).
- 🟡 Recommended: hit by 1 anchor and strongly relevant to the target (important improvement / a paper reviewers will ask about).
- ⚪ Optional: only found via keyword search, not co-cited by any anchor (cross-field / not widely validated new work).

Finally append a "📋 Supplementary Priority Summary" table (priority | paper | co-citation count | reason).

**Balance quantity and precision**: dig as many candidates as possible during citation expansion; in the final output, sort **by descending co-citation count**, listing 🔴🟡 first. Put weak-relevance items with 0 co-citations that you're unsure about in ⚪ or simply omit them, to avoid diluting precision with filler.

**Conciseness principle**: keep the whole output to one screen. Write only a one-line contribution per paper; don't elaborate. Do not attach writing advice, paragraph skeletons, or next-step actions — those are for the user to decide.

## IRON Rules

1. **Links real and reachable** — same as SKILL.md Rule 1
2. **arXiv ID verification** — same as SKILL.md Rule 2
3. **Strictly no bare Paper List** — must have sub-directions, through-line, priority
4. **Priority must have a reason** — each paper in the summary table includes a reason
5. **Search plan first** — show the plan before searching; if the user objects, adjust first
6. **Citation-graph expansion is non-optional** — each sub-direction has at least 1 anchor that went through references + citations expansion; keyword-search-only counts as incomplete.
