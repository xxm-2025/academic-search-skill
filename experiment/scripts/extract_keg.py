#!/usr/bin/env python3
"""Extract the KEG2024-2026 PDFs into cases (title + method_context + gold related work).
Reuses eval/keg_extract_related_sections.py. Output: benchmark/keg_cases.json. One-off."""
import json, sys
from pathlib import Path
from dataclasses import asdict

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY
while REPO != REPO.parent and not (REPO / "academic-search").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "eval"))
from keg_extract_related_sections import build_cases  # noqa: E402

KEG_DIR = REPO / "KEG2024-2026"
OUT = STUDY / "benchmark" / "keg_cases.json"

selected = sorted(p.name for p in KEG_DIR.glob("*.pdf"))
cases = build_cases(KEG_DIR, selected)
rows = []
for c in cases:
    d = asdict(c)
    rows.append(d)
    print(f"{d['paper_id']} | RW_chars={len(d['original_related_work']):5d} | {d['title'][:60]}")
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("WROTE", OUT, "TOTAL", len(rows))
