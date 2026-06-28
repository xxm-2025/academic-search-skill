---
name: academic-search
description: "学术文献调研 workflow。按「收集 → 双向引用扩展 → 筛选 → 分类」四步走，强制 fetch 验证所有论文链接和 arxiv ID。Trigger: 找论文 / 文献调研 / 相关工作 / literature search / related work / citation expansion / 从这篇论文展开 / 帮我找 X 方向 / 查漏补缺 / 补全引用 / 帮我看还缺什么文献 / find missing references / gap analysis。不 trigger: 通用 web 检索 / 非学术内容 / 已有完整文献只需写作 / PRISMA 系统综述。"
---

# Academic Search 

## Composite Entry

当用户一次性要求多个学术写作动作时，按需串联：

| 用户意图 | 执行顺序 |
|---|---|
| 只找论文 / 文献调研 / 生成基本报告 | 跑本 skill |
| 找论文 + 下载 PDF / 分类到本地 | 跑本 skill → 参考 [paper-download-classify.md](paper-download-classify.md) |
| 已有论文 + 写 Related Work 初稿 | 参考 [write-related-work.md](write-related-work.md) |
| 找论文 + 下载 PDF + 写 Related Work 初稿 | 跑本 skill → 参考 [paper-download-classify.md](paper-download-classify.md) → 参考 [write-related-work.md](write-related-work.md) |
| 已有 topic / 核心文献 + 想补全遗漏引用 | 参考 [reference-gap-finder.md](reference-gap-finder.md) |
| 查漏补缺 + 下载 + 写 Related Work | 参考 [reference-gap-finder.md](reference-gap-finder.md) → [paper-download-classify.md](paper-download-classify.md) → [write-related-work.md](write-related-work.md) |

复合任务开始前，用一句话确认将执行哪些步骤；不要让用户反复选择。
运行产物默认写到项目根目录的 `research/<topic-slug>/`，不要写进 skill 目录。

## Workflow

### Step 1 — 收集seed paper

- Google + `arxiv` 关键字**多轮改写搜索**（≥2 轮，展示改写链和每轮意图）
- 顶会官网用 `site:` 限定：`openreview.net` / `aclanthology.org` / `proceedings.mlr.press` / `proceedings.neurips.cc`
- 链接优先级：OpenReview forum > 官方 proceedings > arxiv.org/abs/ID > 各会议 virtual 页面（有 OpenReview 就别只给 arxiv）

### Step 2 — 引用扩展（双向 + 动态 hop）

对每篇 seed paper，**默认同时做**：

- **Backward**（追溯起源）：读 seed 的 Introduction / Related Work 正文 → 抓它**引用了**的 paper
- **Forward**（追踪后续）：用 Google Scholar "Cited by" / Semantic Scholar `citations` 端点 → 找**引用了** seed 的 paper

> **工具降级策略（静态 fetch 为主，浏览器兜底）**：默认用静态 fetch / WebSearch；遇到 ① fetch 超时 / 403 / 反爬，② 需要 Google Scholar "Cited by" 或 forward citations，③ 需读 JS 渲染才出的引用数 —— 才降级到 Playwright MCP（`browser_navigate` + `browser_snapshot`，点 "Cited by" / 翻页）。能用文本拿到就别整页快照，省 token。

**仅在 query 明确要求时切单向**：

- "找 X 的理论起源 / 前驱工作" → 仅 backward
- "找 X 的后续 / 影响扩散 / 最新进展" → 仅 forward

#### Hop 数：按条件动态停止

从 Hop 1 开始递归扩展，**每一轮后检查停止信号**，命中任一即停：

| 停止信号 | 判断标准 |
|---|---|
| **目标数量达成** | 用户要 N 篇 → 当前候选池 ≥ N 且强相关占比 > 50% |
| **边际收益过低** | 本轮新加入 paper 中强相关 < 30%（大多是"提了一嘴"的噪声）|
| **结果饱和** | 本轮新加入 paper 与已有集合重合度 > 70% |
| **硬上限** | 已扩展 **3 轮**（再多容易发散，进入 Step 3 即可）|

**示例判断**：用户要 15 篇 + seed → Hop 1 backward+forward 共抓 25 篇 → 去噪+去重剩 12 篇强相关 → 继续 Hop 2 → Hop 2 新增 8 篇但只 3 篇强相关（<30%）→ 触发边际收益停止 → 进 Step 3。

#### 扩展阶段内部追踪（默认不写进最终输出）

扩展过程中**内部**记录每篇 paper：

- 来源方向（backward / forward）和 hop 层 —— 用于判断停止信号、去重
- 相关性评级（强 / 中 / 弱）—— 用于 Step 3 筛选排序
- 与 seed 的**方法论关系**（"怎么相关"，不是"相关"；例：Reflexion 在 ReAct 的 reason-act 循环上加 verbal feedback）—— 这条**会**出现在最终输出

#### 演化主线（放最终输出开头）

扩展完成后压成 **3-5 条演化主线**（如 reflection / planning / web / software / embodied），作为 TL;DR 放在最终输出最前（详见下文「输出结构」）。

**禁止**：把"仅稍微提到 seed 论文但方法论无关"的论文算进扩展。

### Step 3 — 筛选（四维）

每篇必须覆盖：

| 维度 | 怎么判 |
|---|---|
| 相关性 | 强相关 / 弱相关（需要给理由）|
| 发表状态 | peer-reviewed / preprint / workshop / non-archival |
| 机构 | 顶级 AI lab / 企业 research / 普通学校 |
| 引用数 | 去 Semantic Scholar 或 Google Scholar 实际查，**标注 `as of <date>, according to <source>`**，不同平台会差 |

**不要凭训练知识猜引用数**。

**呈现方式**：四维**全部**并入论文主表的列里（主表 = 标题 + 作者 + 时间 + 链接 + 四维），**不要另起一张"四维筛选"专用表**（和主表字段重复）。相关性也作主表一列（强 / 弱 + 一句理由）。

### Step 4 — 分类输出

- 默认**矩阵形式**：列=论文编号，行=分类维度
- 跨类论文用 **✓ 主** / **○ 副** 双标
- **方法维度**（training-based / training-free / prompting-only）与**应用域维度**（web / code / embodied / science）**不要混在同一轴**
- 至少 4 个类别，不超过 7 个
- 对跨 3 类以上的论文**单独讨论**为什么难单类化

---

## 输出结构（workflow 跑完后的呈现顺序）

所有 query 按这个顺序组织最终输出：

1. **演化主线 / 叙事线** — 3-5 条，TL;DR 放开头让读者先看脉络
2. **论文主表** — Step 3 四维全在列里（标题 + 作者 + 时间 + 链接 + 状态 + 机构 + 引用数 + 相关性）
3. **分类矩阵** — Step 4 的方法维度 + 应用域维度各一张
4. **（可选）核心贡献速览** — 每篇 2-3 句；写作场景（"写 related work"）可合并进主表的"相关性"列，不单独成段

---

## IRON Rules（违反即 fail）

### Rule 1 — 链接必须真实可达

给出任何论文链接前，**实际 fetch 一次**确认 HTTP 200 且页面内容匹配引用。

- 打不开 / 404 / 403 / 空白页 → **不要写出来**
- 不确定但保留 → 标 `[unverified]` 并说明在哪里搜过
- **不要靠 URL 模式推测硬拼链接**（如 `neurips.cc/virtual/2025/poster/XXXXXX`）
- 同一篇论文优先挂稳定链接（OpenReview > arxiv）

### Rule 2 — arxiv ID 必须核对

凡是给出或引用 arxiv ID，**必须实际访问 `https://arxiv.org/abs/<ID>`** 核对标题与作者是否与引用匹配。

- **错配时（ID 指向其他论文）→ 主动搜真实 ID 并给出修正**
- 实例：输入 `RLHF-V @ arxiv:2212.08073` → fetch 发现是 Constitutional AI → 搜出真实 ID `2312.00849` → 输出修正提示
- **不要只凭 ID 结构合理就判真**，ID 结构对不等于引用对
- **访问失败处置**（arxiv / S2 超时或 429）：先换镜像（`ar5iv.org` / arxiv HTML），再降级 Playwright 浏览器核对；仍拿不到才标 `[ID未核]` 并说明卡在哪一步，**禁止默默跳过当作已核**
