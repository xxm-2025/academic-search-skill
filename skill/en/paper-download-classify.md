# Paper Download & Classify

Download already-screened papers into the project workspace and organize them by organic research categories. This workflow only handles "saving to disk and organizing"; it does not redo literature search.

## Workflow

### Step 1 — Confirm the input paper table

The input must contain at least:

- Title
- A verifiable paper link
- Year
- A classification cue or relevance note

If there is no paper table, first run the Academic Search workflow in `SKILL.md`.

### Step 2 — Decide the output location

Do not write run artifacts into the skill's own directory. By default, write to the project root:

```text
research/<topic-slug>/
├── papers/
└── drafts/
```

If the user specifies an output directory, defer to the user's directory.

### Step 3 — Decide local classification folders

Decide which category folders are needed based on the paper set. Classification should serve subsequent reading and writing; do not mechanically copy conferences, years, or affiliations.

Classification principles:

- A folder represents a research category, not a single paper.
- No "one folder per paper."
- The number of folders should be clearly fewer than the number of papers; with a small sample, prefer fewer categories.
- Folder names short and stable, ideally 1–3 English words: `benchmarks`, `methods`, `training-free`, `planning`.
- Prefer organic classification axes: nature of work (method / benchmark / survey), method category (training-based / training-free / prompting-only), task scenario (math / planning / code / web).
- If a paper spans categories, place it only in the primary-category folder, and record the secondary category in metadata.

Default directory shape:

```text
research/<topic-slug>/papers/
├── metadata.md
├── benchmarks/
│   ├── YYYY-short-title-a.pdf
│   └── YYYY-short-title-b.pdf
├── methods/
│   └── YYYY-short-title-c.pdf
└── surveys/
    └── YYYY-short-title-d.pdf
```

Cross-category papers go only in the primary-category folder; write secondary categories into `metadata.md`, and do not copy multiple PDFs.

### Step 4 — Download PDFs

- Prefer official PDFs: OpenReview / arxiv / proceedings
- Before downloading, actually fetch-verify the link is reachable and the page content matches the paper title
- Filename format: `YYYY-short-title.pdf`
- For `short-title`, use lowercase English, hyphens, and digits; avoid Chinese, spaces, full-width symbols, and the Unicode replacement character
- On download failure, keep the metadata record and state the failure reason

### Step 5 — Write metadata

In `research/<topic-slug>/papers/metadata.md`, record:

| Field | Meaning |
|---|---|
| title | Paper title |
| year | Publication year |
| primary_category | Primary category folder |
| secondary_categories | Secondary categories; leave blank if none |
| local_path | Local PDF path; write `missing` if download failed |
| source_url | Verified source link |
| role | A one-sentence positioning of this paper in the research through-line |
| download_status | `downloaded` / `failed` / `skipped` |

## IRON Rules

- Do not download unverified links.
- Do not write PDFs, metadata, or drafts into the skill directory.
- Do not copy multiple PDFs for cross-category papers.
- Do not create empty category folders.
- Do not create a "one folder per paper" structure.
- Do not name PDFs with garbled text, Chinese, or non-portable characters.
- When classification is uncertain, decide by "will this be useful for writing the Related Work later."
