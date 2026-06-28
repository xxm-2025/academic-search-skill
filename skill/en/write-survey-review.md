# Write Survey Review

Use this document only when the user wants to write a long literature review, survey, or review paper, or needs to decide a review type. An ordinary paper's Related Work does not read this by default, to avoid turning a short section into a methodology exposition.

Core goal: organize an "existing paper list" into a reusable research framework, rather than stacking abstracts.

## When to use

Use:

- The user explicitly wants to write a survey / review paper / long literature review
- The user asks to systematically organize a field, a method family, a benchmark landscape, or a research agenda
- The user cares about review type, search boundaries, inclusion/exclusion criteria, or research-gap categorization

Do not use:

- An ordinary paper's 1–3 page Related Work
- Just writing a few background paragraphs from existing papers
- Just finding citations for a method section

## Step 1 — Decide the review type

First decide which review the user actually needs; do not default to systematic review.

| Type | Use case | Output focus |
|---|---|---|
| narrative literature review | Small-scale background review serving a paper or proposal | Research through-line, key gaps, this paper's positioning |
| scoping / mapping review | First map out the landscape; broad topic, boundaries not fully fixed | Taxonomy, research distribution, blank areas |
| state-of-the-art review | Focus on latest progress and future directions | Latest methods, trends, open problems |
| semi-systematic review | Broad topic that is interdisciplinary or conceptually inconsistent | Evolution storylines, thematic clusters, research agenda |
| integrative review | Need to synthesize different theories or methods into a new framework | Taxonomy, conceptual model, theoretical framework |
| systematic review | Very specific research question requiring reproducible screening | Search strategy, inclusion/exclusion, quality appraisal |

If there is no systematic search, quality appraisal, and reproducible screening process, do not call the result a systematic review.

## Step 2 — Set the review boundaries

Before writing, fix:

- research question: what question does this review answer?
- scope: which tasks, methods, fields, and time range are covered?
- exclusion: what seems relevant but does not enter the main line?
- evidence type: do you mainly look at theory, methods, benchmarks, experimental results, or application scenarios?
- output form: is the final product a taxonomy, research agenda, conceptual model, or an ordinary narrative review?

If there are too many references, prefer narrowing the research question rather than mechanically truncating by year or journal.

## Step 3 — Build a Synthesis Matrix

A long review needs a synthesis matrix, not just a paper checklist.

Common row/column fields:

| Field | Use |
|---|---|
| problem | What problem the paper solves |
| method_family | Which method category it belongs to |
| benchmark / data | What data or evaluation it uses |
| assumption | What implicit assumptions it relies on |
| finding | What the main finding is |
| limitation | What limitation it leaves |
| gap_type | Theory / method / evaluation / scenario / data gap |
| role_in_review | foundation / representative / contrast / frontier / outlier |

The matrix serves later synthesis; it need not be shown in full in the final body.

## Step 4 — Organize the section structure

A long review preferably uses:

```text
Introduction
→ Thematic Sections
→ Synthesis / Taxonomy
→ Gaps and Future Agenda
→ Conclusion
```

Within each thematic section, you may lightly use CARS:

1. Territory: what consensus or capability did this group of work establish?
2. Niche: what limitation, controversy, or uncovered space do they leave?
3. Positioning: how does this group of work lead to the next problem, taxonomy, or research agenda?

Do not force every paragraph to state this paper's contribution. For a long review, it matters more that each section has its own mini-conclusion.

## Step 5 — Write Gaps and Research Agenda

Do not write a vague "more research is needed." By default, check along these axes:

- theory: is the explanatory framework insufficient?
- construct: are variables, concepts, or definitions confused?
- method: are methods confined to a certain class of assumptions or tools?
- benchmark / data: is evaluation under-covered, leaked, saturated, or non-reproducible?
- context: are scenarios, populations, languages, tasks, or deployment conditions monolithic?

A good research agenda should convert into concrete questions, e.g.:

```text
Existing work shows A under condition X, but it remains unclear whether A holds under condition Y.
Future work should test B using C, because current evidence cannot distinguish D from E.
```

## Output

Default output:

1. Review-type judgment and boundary statement
2. Synthesis matrix summary
3. Thematic outline
4. Review body draft
5. Gaps and future agenda
6. Limitations of this review: state which steps did not meet the systematic standard

## Rules

- Do not package a small-scale related work as a systematic review.
- Do not order mechanically by paper, author, or year; prefer organizing by theme, method family, evidence type, or gap.
- Do not widen the scope just to look comprehensive; the broader the scope, the more you need explicit boundaries.
- The goal of a review is not to "cover all papers," but to synthesize a reusable framework of understanding.
