"""诊断脚本：跑 gap_finder，捕获完整工具调用轨迹 + 检查 gold 论文是否曾出现在搜索结果中。

回答两个核心问题：
  1. Agent 用了什么搜索策略？（search_papers vs get_paper_references/citations 的占比）
  2. 召回失败发生在哪一层？
     - "never surfaced": gold 论文从未出现在任何工具返回结果里 → 搜索能力/策略问题
     - "surfaced but dropped": gold 出现在结果里，但 agent 最终没写进 references → 筛选/裁剪问题

用法:
    python diagnose_traces.py --input data/_tmp_5papers.jsonl --n 3 [--no-skill]
"""

import argparse
import json
import re
from pathlib import Path

from openai import OpenAI
from rapidfuzz import fuzz

import config
from data_pipeline import load_benchmark
from search_tools import TOOL_SCHEMAS, dispatch_tool
from gap_finder_prompt import (
    build_gap_finder_system_prompt,
    build_gap_finder_user_prompt,
)
from gap_finder_eval import clean_gold_title
from run_eval import extract_generated_citations, normalize_for_matching


def run_with_trace(title, abstract, system_prompt, max_turns):
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=120.0)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_gap_finder_user_prompt(title, abstract)},
    ]
    trace = []            # list of {turn, tool, args, result}
    surfaced_titles = []  # every title returned by any tool

    final_text = ""
    for turn in range(max_turns):
        is_final = turn >= max_turns - 2
        kwargs = dict(model=config.LLM_MODEL_NAME, messages=messages,
                      max_tokens=config.LLM_MAX_TOKENS, temperature=config.LLM_TEMPERATURE,
                      tools=TOOL_SCHEMAS, tool_choice="none" if is_final else "auto")
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            print(f"  [turn {turn}] LLM error: {e}")
            break
        msg = resp.choices[0].message
        if msg.tool_calls and not is_final:
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                result = dispatch_tool(tc.function.name, tc.function.arguments)
                if len(result) > 8000:
                    result = result[:8000] + '..."truncated"}'
                # collect surfaced titles
                try:
                    data = json.loads(result)
                    for key in ("papers", "citations", "references", "results"):
                        for p in data.get(key, []) or []:
                            t = p.get("title")
                            if t:
                                surfaced_titles.append(t)
                except Exception:
                    pass
                trace.append({"turn": turn + 1, "tool": tc.function.name,
                              "args": tc.function.arguments[:160]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            if msg.content and len(msg.content) > 50:
                final_text = msg.content
                break
            if is_final:
                break
    return final_text, trace, surfaced_titles


def title_in_pool(gold_norm, pool_norm, threshold=80):
    for p in pool_norm:
        if fuzz.token_sort_ratio(gold_norm, p) >= threshold:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--no-skill", action="store_true")
    ap.add_argument("--max-turns", type=int, default=config.AGENT_MAX_TURNS)
    args = ap.parse_args()

    papers = load_benchmark(Path(args.input))[: args.n]
    system_prompt = build_gap_finder_system_prompt(with_skill=not args.no_skill)

    agg = {"never": 0, "surfaced_dropped": 0, "found": 0, "gold": 0}
    for p in papers:
        print("\n" + "=" * 90)
        print(f"PAPER {p.paper_id}: {p.title[:80]}")
        final_text, trace, surfaced = run_with_trace(p.title, p.abstract, system_prompt, args.max_turns)

        tool_counts = {}
        for t in trace:
            tool_counts[t["tool"]] = tool_counts.get(t["tool"], 0) + 1
        print(f"  tool calls ({len(trace)}): {tool_counts}")
        print(f"  unique titles surfaced by tools: {len(set(surfaced))}")

        gold = [clean_gold_title(t) for t in p.gold_citation_titles]
        gold = [g for g in gold if len(g) >= 8]
        gen = extract_generated_citations(final_text)
        gold_norm = [normalize_for_matching(g) for g in gold]
        gen_norm = [normalize_for_matching(g) for g in gen]
        pool_norm = [normalize_for_matching(s) for s in set(surfaced)]

        print(f"  gold={len(gold)} generated={len(gen)}")
        for g, gn in zip(gold, gold_norm):
            in_pool = title_in_pool(gn, pool_norm)
            in_gen = title_in_pool(gn, gen_norm)
            agg["gold"] += 1
            if in_gen:
                agg["found"] += 1
                status = "FOUND (written)"
            elif in_pool:
                agg["surfaced_dropped"] += 1
                status = "SURFACED-BUT-DROPPED"
            else:
                agg["never"] += 1
                status = "NEVER-SURFACED"
            print(f"    [{status:22}] {g[:70]}")

    print("\n" + "#" * 90)
    tot = agg["gold"] or 1
    print(f"GOLD TOTAL={agg['gold']}")
    print(f"  FOUND (written to refs):  {agg['found']} ({100*agg['found']/tot:.0f}%)")
    print(f"  SURFACED but DROPPED:     {agg['surfaced_dropped']} ({100*agg['surfaced_dropped']/tot:.0f}%)")
    print(f"  NEVER SURFACED in search: {agg['never']} ({100*agg['never']/tot:.0f}%)")


if __name__ == "__main__":
    main()
