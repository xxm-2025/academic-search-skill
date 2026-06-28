#!/usr/bin/env python3
"""跨 agent 评测：用 Codex CLI (gpt-5.5) 跑文献查漏补缺，复用相同的 S2 后端 + skill + gold + 匹配器。

Codex 通过 shell 调用 `s2cli.py`（与 harness 内部 dispatch_tool 同一套工具），
最终把 Mini-Survey 写到 results/codex/<pid>.md，再用同样的口径打分。
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import run_eval
from gap_finder_eval import clean_gold_title, match_citations_honest

HERE = Path(__file__).parent
CODEX_BIN = "/Applications/Codex.app/Contents/Resources/codex"
ENTRY_SKILL = HERE.parent.parent / "academic-search" / "SKILL.md"
GAP_SKILL = HERE.parent.parent / "academic-search" / "reference-gap-finder.md"
DATA = HERE / "data" / "_tmp_5papers.jsonl"
OUT_DIR = HERE / "results" / "codex"


def load_papers():
    return {json.loads(l)["paper_id"]: json.loads(l) for l in open(DATA)}


def build_prompt(paper: dict, out_path: Path) -> str:
    skill = ENTRY_SKILL.read_text()
    gap = GAP_SKILL.read_text()
    return f"""你是学术文献查漏补缺专家。请对下面这篇论文，找出该领域重要但可能被遗漏的参考文献，并输出一份 Mini-Survey。

## 可用搜索工具（通过 shell 调用，请勿用其它联网方式）
在当前目录用以下命令检索（输出为 JSON）：
- `python3 s2cli.py search_papers '{{"query": "...", "limit": 10}}'`  关键词搜索
- `python3 s2cli.py get_paper_references '{{"paper_id": "<id>", "limit": 20}}'`  反向引用（参考文献）
- `python3 s2cli.py get_paper_citations '{{"paper_id": "<id>", "limit": 20}}'`  前向引用（被引）
- `python3 s2cli.py get_paper_details '{{"paper_id": "<id>"}}'`
- `python3 s2cli.py web_search '{{"query": "..."}}'`

## 检索规范（academic-search 入口）
{skill}

## 查漏补缺工作流
{gap}

## 目标论文
标题：{paper['title']}
摘要：{paper['abstract']}

## 输出要求
1. 先用上面的工具实际检索（关键词搜索找 anchor，再对 anchor 做 references + citations 引文图扩展）。
2. 按 2–4 个子方向组织成 Mini-Survey，每篇标 🔴/🟡/⚪ 优先级 + 一句话贡献。
3. **最后必须**附 `## References` 段，每篇严格用此格式（一行一篇）：
   `[P1] Title: "完整英文标题" | Authors: ... | Venue: ... | Year: ...`
4. 把**完整最终报告**写入文件：`{out_path}`（用文件写入，不要只打印）。
完成后回复 DONE。"""


def run_codex(paper_id: str, model: str, timeout: int = 900) -> tuple[bool, float]:
    paper = load_papers()[paper_id]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{paper_id}.md"
    if out_path.exists():
        out_path.unlink()
    prompt = build_prompt(paper, out_path)
    last_msg = OUT_DIR / f"{paper_id}.last.txt"
    cmd = [
        CODEX_BIN, "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "-m", model,
        "-C", str(HERE),
        "-o", str(last_msg),
        prompt,
    ]
    t0 = time.time()
    print(f"[codex] 启动 {paper_id} (model={model}) ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    print(f"[codex] 退出码 {proc.returncode}, 用时 {dt:.0f}s", flush=True)
    if proc.returncode != 0:
        print("STDERR:", proc.stderr[-800:])
    # 兜底：若没写文件，用 last message
    if not out_path.exists() and last_msg.exists():
        out_path.write_text(last_msg.read_text())
    return out_path.exists(), dt


def score(paper_id: str):
    paper = load_papers()[paper_id]
    out_path = OUT_DIR / f"{paper_id}.md"
    if not out_path.exists():
        print(f"[score] {paper_id}: 无输出文件")
        return
    text = out_path.read_text()
    gen = run_eval.extract_generated_citations(text)
    gold = [clean_gold_title(t) for t in paper["gold_citation_titles"]]
    gold = [t for t in gold if len(t) >= 8]

    def f1(p, r):
        return 0 if p + r == 0 else 2 * p * r / (p + r)

    # 诚实口径
    hm, hpairs = match_citations_honest(gold, gen)
    # 团队 soft 口径
    sm, _ = run_eval.match_citations(gold, gen)
    print(f"\n===== Codex 结果: {paper_id} =====")
    print(f"产出引用数: {len(gen)} | gold: {len(gold)}")
    print(f"诚实口径:  命中={hm:.0f}  P={hm/max(len(gen),1):.3f}  R={hm/len(gold):.3f}  F1={f1(hm/max(len(gen),1), hm/len(gold)):.3f}")
    print(f"soft 口径: 命中={sm:.1f}  P={sm/max(len(gen),1):.3f}  R={sm/len(gold):.3f}  F1={f1(sm/max(len(gen),1), sm/len(gold)):.3f}")
    print("诚实命中对:")
    for p in hpairs:
        print(f"   ✓ {p['gold'][:50]} == {p['generated'][:45]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="ycmWQfjSsA")
    ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    if not args.score_only:
        run_codex(args.paper, args.model, args.timeout)
    score(args.paper)


if __name__ == "__main__":
    main()
