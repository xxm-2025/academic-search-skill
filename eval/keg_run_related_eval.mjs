/**
 * 基于 KEG 样本运行 Related Work 生成与质量对比。
 *
 * 输入: research/keg-related-work-eval/cases.json
 * 输出:
 * - research/keg-related-work-eval/results.json
 * - research/keg-related-work-eval/generated/<paper_id>.md
 * - research/keg-related-work-eval/report.md
 */

import fs from "node:fs";
import path from "node:path";
import { Agent } from "@cursor/sdk";

const REPO_ROOT = path.resolve(process.cwd(), "..");
const OUT_DIR =
  process.env.KEG_EVAL_OUT_DIR && process.env.KEG_EVAL_OUT_DIR.trim().length > 0
    ? path.resolve(REPO_ROOT, process.env.KEG_EVAL_OUT_DIR)
    : path.join(REPO_ROOT, "research/keg-related-work-eval");
const GENERATED_DIR = path.join(OUT_DIR, "generated");
const CASES_PATH = path.join(OUT_DIR, "cases.json");

/**
 * @typedef {{
 *   paper_id: string;
 *   title: string;
 *   pdf_path: string;
 *   method_context: string;
 *   original_related_work: string;
 * }} PaperCase
 */

/**
 * @typedef {{
 *   core_method: string;
 *   cited_works: Array<{name: string; why_cited: string;}>;
 *   writing_focus: string;
 * }} ExtractedSummary
 */

/**
 * @typedef {{
 *   narrative_score: number;
 *   critical_synthesis_score: number;
 *   clarity_score: number;
 *   citation_format_score: number;
 *   overall_score: number;
 *   verdict: string;
 *   strengths: string[];
 *   weaknesses: string[];
 * }} ComparisonScore
 */

function ensureDir(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
}

function readCases() {
  /** @type {PaperCase[]} */
  const cases = JSON.parse(fs.readFileSync(CASES_PATH, "utf8"));
  return cases;
}

async function promptJson(prompt) {
  const text = await promptText(prompt, 180000);
  return JSON.parse(text);
}

async function promptText(prompt, timeoutMs = 180000) {
  const runPrompt = Agent.prompt(prompt, {
    apiKey: process.env.CURSOR_API_KEY,
    model: { id: "composer-2" },
    local: { cwd: REPO_ROOT },
  });
  const timeoutPromise = new Promise((_, reject) => {
    setTimeout(() => reject(new Error(`Agent.prompt timeout after ${timeoutMs}ms`)), timeoutMs);
  });
  const res = await Promise.race([runPrompt, timeoutPromise]);
  return (res.result ?? "").trim();
}

async function promptJsonWithRetry(prompt, label, retries = 2) {
  let lastErr = null;
  for (let i = 0; i <= retries; i += 1) {
    try {
      return await promptJson(prompt);
    } catch (err) {
      lastErr = err;
      console.log(`RETRY ${label} attempt=${i + 1} error=${String(err)}`);
    }
  }
  throw lastErr;
}

async function promptTextWithRetry(prompt, label, retries = 2, timeoutMs = 180000) {
  let lastErr = null;
  for (let i = 0; i <= retries; i += 1) {
    try {
      return await promptText(prompt, timeoutMs);
    } catch (err) {
      lastErr = err;
      console.log(`RETRY ${label} attempt=${i + 1} error=${String(err)}`);
    }
  }
  throw lastErr;
}

async function extractSummary(paperCase) {
  const prompt = `
你是论文写作分析器。请基于以下输入，抽取“核心方法”和“Related Work中被引用的关键工作簇”。
只输出 JSON，不要 Markdown，不要解释。

JSON schema:
{
  "core_method": "1-3句，概括这篇论文的方法/框架",
  "cited_works": [
    {"name":"工作或方向名","why_cited":"一句话说明引用目的"}
  ],
  "writing_focus": "这篇论文的related work在为哪种研究定位服务"
}

论文标题:
${paperCase.title}

方法上下文:
${paperCase.method_context.slice(0, 3200)}

原文 Related Work:
${paperCase.original_related_work.slice(0, 4200)}
`.trim();
  return /** @type {ExtractedSummary} */ (await promptJsonWithRetry(prompt, `extractSummary:${paperCase.paper_id}`));
}

function buildGenerationQuery(paperCase, summary) {
  const cited = summary.cited_works
    .slice(0, 12)
    .map((w, idx) => `- [P${idx + 1}] ${w.name}: ${w.why_cited}`)
    .join("\n");
  return `
请写一版论文级 Related Work，目标风格接近 NeurIPS/ICLR/ACL 主文。
你必须遵循项目内 skill: academic-search/write-related-work.md 的格式约束（标题/小节/数字引用/文末References）。

论文标题:
${paperCase.title}

核心方法:
${summary.core_method}

写作定位:
${summary.writing_focus}

候选引用工作:
${cited}

要求:
1) 2-3 段正文，强调“与本文的关系”而非文献流水账。
2) 正文使用 [P#] 引用，文末给 ## References。
3) 每段末尾有 bridge sentence，最后一句过渡到 Method。
4) 避免冗长句和堆砌术语。
`.trim();
}

async function generateRelatedWork(query) {
  const prompt = `
${query}

只输出最终稿正文，不要解释你是怎么写的。
`.trim();
  return await promptTextWithRetry(prompt, "generateRelatedWork", 2, 360000);
}

async function compareQuality(originalRelated, generatedRelated, title) {
  const prompt = `
你是严格的论文写作评审。比较“原文 Related Work”和“生成稿 Related Work”。
只输出 JSON，不要 Markdown，不要解释。

JSON schema:
{
  "narrative_score": 0-10,
  "critical_synthesis_score": 0-10,
  "clarity_score": 0-10,
  "citation_format_score": 0-10,
  "overall_score": 0-10,
  "verdict": "generated_better | original_better | close",
  "strengths": ["..."],
  "weaknesses": ["..."]
}

论文标题:
${title}

原文 Related Work:
${originalRelated.slice(0, 5200)}

生成稿 Related Work:
${generatedRelated.slice(0, 5200)}
`.trim();
  return /** @type {ComparisonScore} */ (await promptJsonWithRetry(prompt, `compareQuality:${title.slice(0, 40)}`));
}

function buildMarkdownReport(records) {
  const header = [
    "# KEG Related Work 生成质量对比",
    "",
    "| paper_id | title | verdict | overall | narrative | synthesis | clarity | citation |",
    "|---|---|---|---:|---:|---:|---:|---:|",
  ];
  const rows = records.map((r) =>
    `| ${r.paper_id} | ${r.title.replaceAll("|", "/")} | ${r.comparison.verdict} | ${r.comparison.overall_score.toFixed(
      1
    )} | ${r.comparison.narrative_score.toFixed(1)} | ${r.comparison.critical_synthesis_score.toFixed(
      1
    )} | ${r.comparison.clarity_score.toFixed(1)} | ${r.comparison.citation_format_score.toFixed(1)} |`
  );
  const details = records.flatMap((r) => [
    "",
    `## ${r.paper_id} ${r.title}`,
    "",
    `- core_method: ${r.summary.core_method}`,
    `- verdict: ${r.comparison.verdict}`,
    `- strengths: ${r.comparison.strengths.join("；")}`,
    `- weaknesses: ${r.comparison.weaknesses.join("；")}`,
    `- generated_file: \`research/keg-related-work-eval/generated/${r.paper_id}.md\``,
  ]);
  return [...header, ...rows, ...details, ""].join("\n");
}

async function main() {
  ensureDir(OUT_DIR);
  ensureDir(GENERATED_DIR);
  const cases = readCases();
  const records = [];
  for (const paperCase of cases) {
    try {
      console.log(`START ${paperCase.paper_id} ${paperCase.title}`);
      console.log(`STEP summary ${paperCase.paper_id}`);
      const summary = await extractSummary(paperCase);
      const query = buildGenerationQuery(paperCase, summary);
      console.log(`STEP generation ${paperCase.paper_id}`);
      const generated = await generateRelatedWork(query);
      console.log(`STEP compare ${paperCase.paper_id}`);
      const comparison = await compareQuality(
        paperCase.original_related_work,
        generated,
        paperCase.title
      );
      const generatedPath = path.join(GENERATED_DIR, `${paperCase.paper_id}.md`);
      fs.writeFileSync(generatedPath, generated + "\n", "utf8");
      records.push({
        paper_id: paperCase.paper_id,
        title: paperCase.title,
        summary,
        query,
        comparison,
      });
      console.log(`DONE ${paperCase.paper_id} ${paperCase.title}`);
    } catch (err) {
      console.log(`FAILED ${paperCase.paper_id} error=${String(err)}`);
      records.push({
        paper_id: paperCase.paper_id,
        title: paperCase.title,
        summary: { core_method: "", cited_works: [], writing_focus: "" },
        query: "",
        comparison: {
          narrative_score: 0,
          critical_synthesis_score: 0,
          clarity_score: 0,
          citation_format_score: 0,
          overall_score: 0,
          verdict: "close",
          strengths: [],
          weaknesses: [String(err)],
        },
        error: String(err),
      });
    }
  }

  const resultsPath = path.join(OUT_DIR, "results.json");
  fs.writeFileSync(resultsPath, JSON.stringify(records, null, 2), "utf8");
  const reportPath = path.join(OUT_DIR, "report.md");
  fs.writeFileSync(reportPath, buildMarkdownReport(records), "utf8");
  console.log(`WROTE ${resultsPath}`);
  console.log(`WROTE ${reportPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
