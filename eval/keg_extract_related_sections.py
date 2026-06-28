"""
从 KEG2024-2026 论文 PDF 中提取用于 Related Work 评测的输入样本。

输出 JSON 包含：
1) 论文标题与路径
2) 原文 Related Work 段落（用于对比）
3) 前文上下文（用于抽取核心方法）
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from PyPDF2 import PdfReader


@dataclass
class PaperCase:
    """单篇论文的评测输入样本。"""

    paper_id: str
    title: str
    pdf_path: str
    method_context: str
    original_related_work: str


def extract_pdf_text(pdf_path: Path) -> str:
    """读取 PDF 全文并拼接为字符串。"""
    reader = PdfReader(str(pdf_path))
    chunks: List[str] = []
    for page in reader.pages:
        chunks.append(page.extract_text() or "")
    return "\n".join(chunks)


def normalize_space(text: str) -> str:
    """归一化空白字符，便于正则切段。"""
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_related_work_block(text: str, max_chars: int = 9000) -> str:
    """提取 Related Work 主体段落。"""
    start_match = re.search(r"\bRelated\s+Work\b", text, flags=re.IGNORECASE)
    if not start_match:
        return ""
    start_idx = start_match.start()
    tail = text[start_idx:]
    end_patterns = [
        r"\n\s*\d+(\.\d+)?\s+(Experiments|Evaluation|Method|Approach|Conclusion|References)\b",
        r"\n\s*References\b",
        r"\n\s*Acknowledg(e)?ments?\b",
    ]
    end_idx = len(tail)
    for pattern in end_patterns:
        m = re.search(pattern, tail, flags=re.IGNORECASE)
        if m:
            end_idx = min(end_idx, m.start())
    block = tail[: min(end_idx, max_chars)]
    return normalize_space(block)


def extract_method_context(text: str, related_block: str, max_chars: int = 4000) -> str:
    """提取 Related Work 之前的上下文，帮助后续总结核心方法。"""
    if not related_block:
        return normalize_space(text[:max_chars])
    idx = text.find(related_block.split("\n", 1)[0][:60])
    if idx <= 0:
        idx = max(text.lower().find("related work"), 0)
    start = max(0, idx - max_chars)
    return normalize_space(text[start:idx])


def build_cases(keg_dir: Path, selected_files: List[str]) -> List[PaperCase]:
    """为指定论文列表构建评测样本。"""
    cases: List[PaperCase] = []
    for i, filename in enumerate(selected_files, start=1):
        pdf_path = keg_dir / filename
        text = normalize_space(extract_pdf_text(pdf_path))
        related = extract_related_work_block(text)
        method_ctx = extract_method_context(text, related)
        title = filename.replace(".pdf", "").strip()
        cases.append(
            PaperCase(
                paper_id=f"keg_{i:02d}",
                title=title,
                pdf_path=str(pdf_path),
                method_context=method_ctx,
                original_related_work=related,
            )
        )
    return cases


def main() -> None:
    repo_root = Path("/Users/xinming/Desktop/cc-claw/claude-code-main")
    keg_dir = repo_root / "KEG2024-2026"
    out_dir = repo_root / "research" / "keg-related-work-eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_files = [
        "AGENTIF- Benchmarking Instruction Following of Large Language Models in Agentic Scenarios.pdf",
        "Agentic Reward Modeling- Integrating Human Preferences with Verifiable Correctness Signals for Reliable Reward Systems.pdf",
        "DeepDive- Advancing Deep Search Agents with Knowledge Graphs and Multi-Turn RL.pdf",
        "LongBench- A Bilingual, Multitask Benchmark for Long Context Understanding.pdf",
        "SEAKR- Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation.pdf",
    ]

    cases = build_cases(keg_dir, selected_files)
    json_path = out_dir / "cases.json"
    json_path.write_text(
        json.dumps([asdict(case) for case in cases], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"WROTE {json_path}")
    print(f"TOTAL_CASES {len(cases)}")


if __name__ == "__main__":
    main()
