/**
 * 用 Cursor TypeScript SDK 批量运行搜索评估。
 *
 * 输入 eval cases JSONL，逐条调用本地 Cursor Agent，并把原始响应写成 raw
 * outputs JSONL。baseline/tool 两种模式只改变 prompt，输出格式保持一致，
 * 方便后续用 normalize_results.py 和 score_search.py 自动打分。
 */

import { Agent, CursorAgentError } from "@cursor/sdk";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

type PaperRef = {
  title: string;
  authors?: string;
  year?: number;
  url?: string;
  arxiv_id?: string;
  doi?: string;
};

type EvaluationCase = {
  case_id?: string;
  id?: string;
  source: string;
  query: string;
  query_date?: string;
  gold_papers: PaperRef[];
};

type RunnerArgs = {
  casesPath: string;
  outputPath: string;
  system: string;
  mode: "baseline" | "tool";
  maxPapers: number;
  model: string;
  cwd: string;
  resume: boolean;
  retries: number;
  retryDelayMs: number;
};

const outputSchema = `只输出一个 JSON object，不要 Markdown，不要解释：
{
  "predicted_papers": [
    {
      "title": "论文标题",
      "authors": "作者；不知道可留空",
      "year": 2024,
      "url": "稳定论文链接；优先 arXiv/OpenReview/ACL/PMLR/proceedings",
      "arxiv_id": "如果有",
      "doi": "如果有",
      "reason": "一句话说明为什么相关"
    }
  ]
}`;

function parseArgs(argv: string[]): RunnerArgs {
  const values = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || value === undefined) {
      throw new Error(`参数格式错误: ${key ?? ""} ${value ?? ""}`);
    }
    values.set(key.slice(2), value);
  }

  const mode = values.get("mode");
  if (mode !== "baseline" && mode !== "tool") {
    throw new Error("--mode 必须是 baseline 或 tool");
  }

  return {
    casesPath: required(values, "cases"),
    outputPath: required(values, "output"),
    system: required(values, "system"),
    mode,
    maxPapers: Number(values.get("max-papers") ?? "50"),
    model: values.get("model") ?? "composer-2",
    cwd: values.get("cwd") ?? process.cwd(),
    resume: values.get("resume") === "true",
    retries: Number(values.get("retries") ?? "3"),
    retryDelayMs: Number(values.get("retry-delay-ms") ?? "10000"),
  };
}

function required(values: Map<string, string>, key: string): string {
  const value = values.get(key);
  if (!value) {
    throw new Error(`缺少参数 --${key}`);
  }
  return value;
}

function readJsonl(filePath: string): EvaluationCase[] {
  const content = fs.readFileSync(filePath, "utf8");
  return content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as EvaluationCase);
}

function readCompletedCaseIds(filePath: string): Set<string> {
  if (!fs.existsSync(filePath)) {
    return new Set();
  }
  const content = fs.readFileSync(filePath, "utf8");
  const ids = new Set<string>();
  for (const line of content.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const value = JSON.parse(trimmed) as { case_id?: string; raw_response?: string };
      if (value.case_id && value.raw_response && value.raw_response.trim().length > 0) {
        ids.add(value.case_id);
      }
    } catch {
      // 忽略坏行，避免一次半写入导致整个 resume 失败。
    }
  }
  return ids;
}

function appendJsonl(filePath: string, value: Record<string, JsonValue>): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.appendFileSync(filePath, `${JSON.stringify(value)}\n`, "utf8");
}

function caseId(item: EvaluationCase): string {
  const value = item.case_id ?? item.id;
  if (!value) {
    throw new Error("case 缺少 case_id/id");
  }
  return value;
}

function buildPrompt(item: EvaluationCase, mode: "baseline" | "tool", maxPapers: number): string {
  const dateConstraint = item.query_date
    ? `\n搜索时点约束：只返回 ${item.query_date} 之前发表的论文。`
    : "";

  if (mode === "baseline") {
    return `你正在做学术论文搜索评估。请根据 query 找出最相关的论文，最多返回 ${maxPapers} 篇。${dateConstraint}

Query:
${item.query}

要求：
- 尽量覆盖所有符合 query 的论文，而不是只给代表作。
- 不要返回不存在的论文。
- 同一篇论文只返回一次。
- 如果能确认 arXiv ID 或 DOI，必须填写。

${outputSchema}`;
  }

  return `你正在做学术论文搜索评估。请使用 academic-search workflow 的方法完成搜索：
1. 先围绕 query 改写多轮检索词。
2. 从 seed papers 出发做 backward / forward citation expansion。
3. 对候选论文按 query 条件筛选，优先保证 recall，再控制 precision。
4. 返回最多 ${maxPapers} 篇最相关论文。${dateConstraint}

Query:
${item.query}

硬性要求：
- 只评估搜索质量，不需要下载 PDF，不需要写 Related Work。
- 不要返回不存在的论文。
- 同一篇论文只返回一次。
- 如果能确认 arXiv ID 或 DOI，必须填写。

${outputSchema}`;
}

async function runOne(item: EvaluationCase, args: RunnerArgs): Promise<void> {
  const prompt = buildPrompt(item, args.mode, args.maxPapers);
  const startedAt = Date.now();

  for (let attempt = 1; attempt <= args.retries + 1; attempt += 1) {
    try {
    const result = await Agent.prompt(prompt, {
      apiKey: process.env.CURSOR_API_KEY,
      model: { id: args.model },
      local: { cwd: args.cwd },
    });

    appendJsonl(args.outputPath, {
      case_id: caseId(item),
      system: args.system,
      raw_response: result.result ?? "",
      metadata: {
        elapsed_sec: (Date.now() - startedAt) / 1000,
        status: result.status,
      },
    });
    return;
  } catch (error) {
    if (attempt <= args.retries) {
      await sleep(args.retryDelayMs * attempt);
      continue;
    }
    const message = error instanceof CursorAgentError ? error.message : String(error);
    appendJsonl(args.outputPath, {
      case_id: caseId(item),
      system: args.system,
      raw_response: "",
      metadata: {
        elapsed_sec: (Date.now() - startedAt) / 1000,
        error: message,
      },
    });
    return;
  }
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const cases = readJsonl(args.casesPath);
  const completedCaseIds = args.resume ? readCompletedCaseIds(args.outputPath) : new Set<string>();
  if (!args.resume && fs.existsSync(args.outputPath)) {
    fs.rmSync(args.outputPath);
  }

  for (const item of cases) {
    if (completedCaseIds.has(caseId(item))) {
      continue;
    }
    await runOne(item, args);
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
