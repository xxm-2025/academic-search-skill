#!/usr/bin/env python3
"""Rebuild rw_nomcp_glm51.md so the Ground Truth is formatted like the generated
section (bold subsection lead-ins, real paragraphs) and shown EXPANDED (no <details>).

- generated prose: taken as-is from the current file (between '### Generated' and the GT block)
- ground truth: re-pulled from keg_cases.json, reflowed (unwrap PDF line breaks, drop page
  numbers + figure-glyph blocks, de-hyphenate), then split into bold subsections per paper.
Idempotent on the current layout."""
import re, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SRC = STUDY / "generated" / "related_work_compare.md"
CASES = {c["paper_id"]: c for c in
         json.loads((STUDY / "benchmark" / "keg_cases.json").read_text(encoding="utf-8"))}

# Original subsection headings (verbatim, in order) for each gold Related Work.
# Papers absent here have no internal subsections -> rendered as a single block.
SUBSECTIONS = {
    "keg_03": ["RL for Deep Search Agents.", "Aligning LLMs with Rubric Rewards."],
    "keg_04": ["Reinforcement Learning for LLMs.", "Deep Search Agents."],
    "keg_06": ["Long Context Modeling Techniques.", "Evaluation for Long Context Understanding."],
    "keg_07": ["Reward Models in LLM era", "Reward Model Evaluation"],
    "keg_08": ["Retrieval Augmented Generation", "Self-awareness in Internal States of LLMs"],
    "keg_09": ["LLMs for Human Simulation", "LLMs for Education"],
    "keg_10": ["Limitations of In-context Learning and LLMs", "LLM Alignment"],
}

# Restore common compounds wrongly merged by de-hyphenation at line breaks.
FIX = {
    "instructionfollowing": "instruction-following",
    "selfawareness": "self-awareness",
    "selfaware": "self-aware",
    "selfknowledge": "self-knowledge",
    "selfcorrect": "self-correct",
    "incontext": "in-context",
}


def reflow_gt(t):
    lines = t.split("\n")
    cleaned, skip = [], False
    for ln in lines:
        s = ln.strip()
        if s == "Legends":            # start of a figure-legend glyph block
            skip = True
            continue
        if skip:
            if s.startswith("Figure"):
                skip = False
            continue
        if re.fullmatch(r"\d{1,5}", s):           # page number
            continue
        if s.startswith("Figure ") and ":" in s:  # stray figure caption
            continue
        ascii_alpha = sum(c.isascii() and c.isalpha() for c in s)
        if s and ascii_alpha < 2 and len(s) <= 30:  # glyph fragment
            continue
        cleaned.append(ln)
    text = "\n".join(cleaned)
    text = re.sub(r"(\w)-\n\s*(\w)", r"\1\2", text)   # de-hyphenate broken words
    text = re.sub(r"\s*\n\s*", " ", text)             # unwrap remaining line breaks
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text


def format_gt(pid, raw):
    if not raw:
        return "*(no gold related work)*"
    t = reflow_gt(raw)
    t = re.sub(r"^(Related Works?|RELATED WORK)\s*", "", t)  # drop the section title prefix
    for a, b in FIX.items():
        t = t.replace(a, b)
    for title in SUBSECTIONS.get(pid, []):
        lead = "\n\n**" + title.rstrip(".") + ".** "
        t = t.replace(title + " ", lead, 1)   # first (capitalized) occurrence = the heading
    return t.strip()


def split_papers(md):
    return [p for p in re.split(r"\n(?=## keg_)", md) if p.startswith("## keg_")]


def main():
    md = SRC.read_text(encoding="utf-8")
    out = [
        "# KEG Related Work — Generated (no-MCP) vs Ground Truth",
        "",
        "> `glm-5.1` drafts each Related Work grounded **only** on Semantic Scholar "
        "citation-expansion candidates (no browser). Skill: `academic-search/write-related-work.md`.",
        "> Each paper shows the **generated** section followed by the **original** Related Work, "
        "both in the same format.",
        "",
    ]
    for p in split_papers(md):
        pid = re.match(r"## (keg_\d+)", p).group(1)
        title = re.match(r"## keg_\d+ — (.*)", p).group(1).strip()
        note = (re.search(r"^\*(.*)\*$", p, re.M) or [None, ""])
        note = note[1] if note[0] else ""
        gen = re.search(r"### Generated\n\n(.*?)\n+(?:<details>|### Ground Truth)", p, re.S)
        gen = gen.group(1).strip() if gen else "*(missing)*"
        gen = re.sub(r"^#{1,3}\s*Related Works?\s*\n+", "", gen)  # drop redundant body heading
        gt = format_gt(pid, CASES.get(pid, {}).get("original_related_work", ""))

        out += [
            "---", "",
            f"## {pid} — {title}",
            f"*{note}*", "",
            "### Generated", "",
            gen, "",
            "### Ground Truth (original)", "",
            gt, "",
        ]
    SRC.write_text("\n".join(out), encoding="utf-8")
    print("WROTE", SRC, "papers:", len(split_papers(md)))


if __name__ == "__main__":
    main()
