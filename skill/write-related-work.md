# Write Related Work

基于已有论文集合生成 Related Work 初稿。这个流程只处理写作组织，不重新找论文，也不负责下载 PDF。

理论参考：需要处理长篇综述、survey 或 review 类型选择时，再参考 [write-survey-review.md](write-survey-review.md)；普通 related work 不要展开成写作理论说明。

## Workflow

### Step 1 -- 判断用户是否已有研究想法

先判断用户是否已经给出自己的研究想法，例如 thesis、方法草图、实验计划、要批判的对象、目标 venue 或 seminar 主题。

| 情况 | 写法 |
|---|---|
| 用户已有研究想法 | 围绕用户想法写，把已有论文组织成"为什么需要这项工作"的论证链 |
| 用户只有主题方向 | 先发散组织 2-3 个可能 framing，再选择最自然的一种写初稿 |
| 用户只给论文集合 | 写 exploratory related work，并明确标注"可能的研究切入点" |

开始写正文前尽量明确：

- 本文研究问题是什么
- 本文方法或观点和已有工作的差异是什么
- 初稿面向论文、proposal、seminar 还是普通报告

如果缺少关键信息，只问最少问题；能从用户上下文推断的不要重复问。

### Step 2 -- 确定输出位置

不要把初稿写进 skill 所在目录。默认写到项目根目录：

```text
research/<topic-slug>/drafts/related-work.md
```

如果用户指定了输出目录或已有草稿文件，以用户指定位置为准。

### Step 3 -- 读取已有论文集合

优先使用：

1. `research/<topic-slug>/papers/metadata.md`
2. `SKILL.md` 生成的论文主表
3. `reference-gap-finder.md` 生成的 Mini-Survey 报告（查漏补缺场景下，子方向分类和优先级标注可直接复用为叙事线骨架）
4. 用户指定的 PDF、笔记或草稿

读取时建立内部映射，但默认不完整暴露在正文里：

| 字段 | 含义 |
|---|---|
| paper_role | `foundation` / `method` / `benchmark` / `critique` / `closest-work` / `survey` |
| citation_intent | `background` / `method-use` / `comparison` / `limitation` / `support` |
| relation_to_user_idea | `supports` / `contrasts` / `extends` / `exposes-gap` / `competes` |

无法判断时标 `neutral`，不要强行解释引用功能。

### Step 4 -- 组织叙事线

如果上游输入来自 `reference-gap-finder.md` 的 Mini-Survey，直接用它的子方向作为 thematic lines 骨架，不要重新分类。在此基础上用 CARS 展开即可。

其他情况：不要按论文逐篇堆砌。先把论文压成 2-4 条 thematic lines，每条线对应本文的一个贡献维度。常见分法：上游方向+本文方向 | 技术线A+技术线B | 同领域前序+最近竞品 | 问题背景+方法背景。小节标题用领域术语（如 "Retrieval Augmented Generation"），不用泛化词（如 "Background"）。

**先定 framing 再写**：动笔前先选定一种切分（优先选与本文贡献维度一一对应的那种），避免每次发散出不同版本。method 论文**优先**在 Related Work 开头加一句**总览句**，点明本文横跨的几个子领域（如 WebGLM 开头 "…requires cross-domain collaboration, including A, B, C…"），再分小节展开（不强制，但缺了通常会让分节显得松散）。

每条线内部用轻量 CARS 检查：

1. **Territory**：共识/范式是什么？高密度分组引用，一句概括多篇（3-8 个引用）
2. **Niche**：留下什么缺口？用 "However/Despite/While" 转折
3. **Positioning**：这条线如何连接到用户的研究想法？

Move 3 不必每段都写；但关键叙事线结尾必须自然转到用户问题。整个 Related Work 最后一句应过渡到 Method。

**引用组织**：与本文差异越大 -> 分组引用一句带过；越接近 -> 单独展开 2-3 句 + 显式指出区别（"Unlike.../In contrast.../While X only..."）。按方法维度分类，不按时间。远关系工作**倾向成组带过**，不要逐篇一句罗列：

- 逐篇罗列（避免）：`A proposed X (a, 2023). B introduced Y (b, 2024). C presented Z (c, 2024).`
- 分组带过（更像论文）：`Sparse and efficient attention reduces the quadratic cost of self-attention (a, 2023; b, 2024; c, 2024).`

**定位语言**：不写 "No prior work" / "we are the first"；用 "X remains underexplored" / "Existing methods overlook..." / "resulting in a gap"。

### Step 5 -- 生成初稿

先内部生成 paragraph plan，再写自然正文。paragraph plan 至少包含：

| 字段 | 含义 |
|---|---|
| topic | 段落主题句 |
| claim | 这段要证明的主张 |
| citations | 支撑论文 |
| bridge | 这段如何服务用户研究想法 |

**默认只输出 Related Work 正文初稿**——正文要能直接粘进论文。paragraph plan 只在内部使用，不要打印。

以下为**按需产物**：只有用户明确要、或正文里有需要用户确认的关键事实时才附在正文之后，并用 `--- 以下为自查，不属于正文 ---` 分隔。不要默认全量输出，避免喧宾夺主：

- 简短 paragraph-citation mapping（用户要审引用时）
- 需要用户补充的本文方法细节（有就列，没有可省）
- claim-citation audit：只列强 claim、综合性 claim、证据不足 claim（用户要核验时）

### Step 6 -- 自查与收敛（写完初稿后必做一遍）

初稿往往偏长、偏散。按下面几个问题照一遍镜子，命中就改。这些是**判断而非硬指标**，依论文和领域自适应，不要为凑数而改：

- **能删吗？** 有没有删掉也不影响"定位本文"的句子（重复铺垫、可有可无的逐篇介绍）？有就删。Related Work 通常比初稿短。
- **太逐篇？** 有没有连续几句都是"X 做了…。Y 做了…"式罗列远关系工作？合并成一句分组引用。
- **bridge 太密？** 是不是几乎每个小节都以"与之不同，本文…"收尾？通常只需在最近竞品段 + 整篇最后一句回扣本文，其余段落允许只交代脉络。
- **缺总览句？**（method 论文）开头有没有一句点明本文横跨的子领域？没有就考虑加。
- **数字/专名可靠吗？** 正文里每个具体数字、每个数据集/系统名，是不是都能在候选信息或本文 context 里找到出处？找不到的数字删掉或标 `[需要核验]`，拿不准的专名退回 `(Author, year)`。
- **正文干净吗？** 默认只交付正文，正文要能直接粘进论文。若确需附 mapping / audit（用户要审），必须放正文之后、用 `--- 以下为自查，不属于正文 ---` 分隔，绝不混进正文段落。

## Writing Rules

- 不要编造引用。
- **不要编造定量细节**：数据集规模、样本数、约束/任务数量、token/词数、准确率等**具体数字**，只有在候选论文信息或用户提供的本文 context 里明确出现时才可写；否则改用定性描述（"large-scale"/"thousands of"）或标 `[需要核验]`。绝不为了具体而臆造精确值（如"707 instructions / 11.9 constraints"这类）。
- **核对专名**：写 "SystemName (Author, year)" 前，确认该 (Author, year) 文献确实就是这个数据集/系统/方法。拿不准就只写 `(Author et al., year)` 不安名字，或标 `[需要核验]`，不要张冠李戴（如把 2WikiMultiHopQA 写成 HotpotQA）。
- **相关性闸（防止把真实候选用错地方）**：
  - 描述**本文方法/贡献**的句子（"our method…"/"SEAKR derives…"/"CaRR decomposes…"）末尾**不要挂他人引用**——本文的做法不靠别人的论文支撑。要点评竞品就另起一句。
  - 引用必须与该句论点**直接相关**：benchmark / 数据集类候选（如某某 QA dataset、某某 reading-comprehension dataset）只能用来支撑"评测/数据"类陈述，**不得**用来支撑方法机制或推理策略的主张。
  - 宁可少引也不要凑数：候选与本句关系勉强（只是同年/同领域）就不引。每个引用都该能回答"它在支撑这句话的哪个具体论点"。
- 不要把"相关"写成"解决了同一个问题"，除非论文确实如此。
- 每段必须有清晰主题句。
- 优先写研究脉络，不写论文流水账。
- 不确定的论断标 `[需要核验]`。
- 如果用户已有目标 venue 或写作风格，优先贴近目标风格。
- 不要把 draft 写在 skill 文档旁边。
- 不要为了展示 workflow 牺牲正文流畅度；workflow 产物服务检查，正文要像正常论文段落。
- 最接近的竞品必须有 "however/unlike/in contrast" 显式对比，不能只列不评。
- 只有最近竞品 / 直接相关的叙事线段尾必须有 bridge 连回本文；纯背景段允许只交代脉络、不强行点题（每段都硬拉回本文反而冗余）。整篇最后一句过渡到 Method。
- Related Work 越短越好，只要能清晰定位本文即可；写完按 Step 6 删冗余、不必凑长。长度随论文而定（benchmark 常 1–2 段，method 常 2–4 节；参考非硬限）。
- 正文要能直接粘进论文：paragraph plan / citation mapping / claim audit 一律放正文之后并用分隔线标注"不属于正文"，不要糊在正文段落之间。
