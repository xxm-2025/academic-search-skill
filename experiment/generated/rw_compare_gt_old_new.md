# No-MCP Related Work: Ground Truth vs OLD gen vs NEW gen (v2, after skill change)

> 三段对照：每篇先放原文 Related Work（ground truth），再放旧版生成，再放改 skill 后的新版生成。


================================================================================

# keg_03 — Chaining the Evidence- Robust Reinforcement Learning for Deep Search Agents with Citation-Aware Rubric Rewards

## ① Ground Truth（原文 Related Work）

```text
Related Works
RL for Deep Search Agents.
Recently, RL has
emerged as a critical technique for enhancing deep
search agents (OpenAI, 2025a; Jin et al., 2025a).
Existing works can be broadly divided into two cat-
egories. The first category focuses on complex QA
data synthesis and infrastructure design to support
RL training (Gao et al., 2025; Wu et al., 2025a; Li
et al., 2025b; Lu et al., 2025; Liu et al., 2025b; Li
8

et al., 2025a; Team et al., 2025), and the second
category focuses on improving RL algorithms to
better fit multi-turn agentic settings (Feng et al.,
2025; Dong et al., 2025c,a). Nonetheless, these
works typically rely solely on outcome rewards,
with limited attention devoted to addressing the
their limitations. E-GRPO (Zhao et al., 2025) pro-
poses to use the entity match rate as the fine-grained
rewards for incorrect rollouts to distinguish “near-
miss” samples from complete failures. However, it
relies on gold annotations for intermediate hidden
entities, and we also observed that applying fine-
grained rewards for incorrect rollouts may mislead
the RL optimization (see Sec. 3.4).
Aligning LLMs with Rubric Rewards.
Re-
cently, a series of works have explored the use
of rubrics (Arora et al., 2025; Asai et al., 2024)
in aligning LLMs for complex instruction follow-
ing (Lambert et al., 2024; Dong et al., 2025b; Peng
et al., 2025) and long-form generation tasks (Gunjal
et al., 2025; Shao et al., 2025a), where traditional
reward models fail to provide reliable supervision
signals. Specifically, they equip each training in-
stance with a list of verifiable rubrics, and the re-
ward of a model response is given by the ratio of its
satisfied rubrics. Some works also explore evolv-
ing rubrics during training by contrasting multiple
model rollouts (Shao et al., 2025a; Rezaei et al.,
2025; Wu et al., 2025b). In this work, we show that
rubric rewards can be utilized to supervise agents’
reasoning processes, serving as an effective auxil-
iary of traditional outcome rewards.
```

## ② OLD 生成（改 skill 前）

`- finish=`stop` | 71.4s | gen=5921 chars | S2 candidates=40 (refs=33 / cits=7)`

## Related Work

### LLM-Based Deep Search Agents

Recent advances in LLM-based agents have enabled autonomous multi-step web search for complex, knowledge-intensive questions. Early efforts established prompting frameworks and tool-use integration for general agent systems (Yao et al., 2023; Wang et al., 2023), while subsequent work has increasingly turned to training agents through reinforcement learning. Search-R1 (Jin et al., 2025) trains LLMs to interleave reasoning with search engine calls using outcome-based RL, and WebDancer (Wu et al., 2025) extends this paradigm to multi-hop information seeking with synthetic trajectory data. WebSailor and WebSailor-V2 (Li et al., 2025) scale RL training with synthetic data to close the gap with proprietary agents, while WebExplorer (Liu et al., 2025) emphasizes long-horizon exploration through iterative environment interaction. DeepDive (Lu et al., 2025) incorporates knowledge graphs into multi-turn RL for deep search, and Gao et al. (2025) tackle long-horizon agentic search via large-scale asynchronous RL. Foundation models such as GLM-4.5 (Zeng et al., 2025) and Kimi-researcher have further integrated deep search as a core agentic capability, and benchmarks including BrowseComp (Wei et al., 2025), BrowseComp-ZH (Zhou et al., 2025), and GAIA (Mialon et al., 2023) provide challenging evaluation suites. Despite this rapid progress, the predominant training signal remains a binary outcome reward indicating whether the final answer is correct. Such coarse supervision fails to penalize shortcut exploitation—where agents reach correct answers through incomplete or hallucinated reasoning steps—and provides no incentive to construct faithful evidence chains. Our work addresses this gap by introducing fine-grained, citation-aware rubric rewards that explicitly evaluate the multi-step reasoning process.

### Reinforcement Learning for LLMs

Group Relative Policy Optimization (GRPO), introduced by DeepSeekMath (Shao et al., 2024), has become a widely adopted RL algorithm for LLM training due to its simplicity and effectiveness. TÜLU 3 (Lambert et al., 2024) integrates RL into a comprehensive post-training pipeline, and Group-in-Group Policy Optimization (Feng et al., 2025) extends GRPO with hierarchical credit assignment for agent training. While these methods advance RL algorithms and training pipelines, they predominantly rely on outcome-level rewards. Our C-GRPO builds on GRPO but augments it with process-level rubric rewards, enabling more granular supervision over multi-step search reasoning.

### Rubric-Based and Process Reward Design

Designing rewards beyond binary outcomes has gained traction for tasks lacking verifiable answers. Rubrics as Rewards (Gunjal et al., 2025) elicits rubric-based reward signals for free-form generation, and Online Rubrics Elicitation (Rezaei et al., 2025) derives rubrics from pairwise comparisons. RLAC (Wu et al., 2025) employs adversarial critics for free-form generation tasks, and Zhao et al. (2025) repurpose synthetic data for fine-grained search agent supervision. However, these approaches do not jointly address the specific requirements of deep search: verifying that each reasoning hop is grounded in retrieved evidence, that citations are accurate, and that evidence chains connect coherently to the final answer. In contrast, CaRR decomposes complex questions into single-hop rubrics that require explicit entity identification, citation support, and evidence chain completion, providing a reward signal tailored to the multi-hop search process. We next describe the CaRR framework and C-GRPO training procedure in detail.

---

**Paragraph–Citation Mapping**

| Paragraph | Topic | Key Citations | Bridge to This Work |
|---|---|---|---|
| §1 Deep Search Agents | Training paradigms for multi-step web search agents | Yao et al. (2023); Wang et al. (2023); Jin et al. (2025); Wu et al. (2025); Li et al. (2025); Liu et al. (2025); Lu et al. (2025); Gao et al. (2025); Zeng et al. (2025); Wei et al. (2025); Zhou et al. (2025); Mialon et al. (2023) | Existing agents rely on outcome rewards → CaRR provides process-level supervision |
| §2 RL for LLMs | GRPO and RL training pipelines | Shao et al. (2024); Lambert et al. (2024); Feng et al. (2025) | C-GRPO extends GRPO with rubric rewards |
| §3 Rubric-Based Rewards | Fine-grained reward design beyond binary outcomes | Gunjal et al. (2025); Rezaei et al. (2025); Wu et al. (2025); Zhao et al. (2025) | Prior rubric rewards lack citation grounding and evidence chain verification → CaRR fills this gap |

**Items Requiring User Confirmation**

- Whether Kimi-researcher should receive a formal citation or remain as an unattributed system reference.
- Whether DeepSeek-v3 (used as a base model, if applicable) should appear in Related Work or be reserved for the Experiments section.
- The exact relationship between Zhao et al. (2025) and CaRR—both address fine-grained search agent supervision; if Zhao et al. is a direct precursor or concurrent work, a more detailed contrast paragraph may be warranted.

**Claim–Citation Audit**

| Claim | Strength | Supporting Evidence |
|---|---|---|
| Existing deep search agents primarily use binary outcome rewards | Strong | Search-R1, WebDancer, WebSailor, DeepDive all described as using outcome-based RL |
| Shortcut exploitation is an observed failure mode in outcome-RL search agents | Strong | DeepDive dataset explicitly contains shortcut solution cases [candidate 30] |
| Rubric-based rewards have not been applied to citation-grounded multi-hop search | Moderate | Gunjal et al. (2025) and Rezaei et al. (2025) target free-form generation; Zhao et al. (2025) targets search supervision but [needs verification] whether it includes citation verification |
| C-GRPO extends GRPO with process-level rewards | Strong | Direct methodological contribution; GRPO origin traced to Shao et al. (2024) |

## ③ NEW 生成（改 skill 后，v2）

`- finish=`length` | 215.6s | gen=5382 chars | S2 candidates=40 (refs=33 / cits=7)`

## Related Work

Training robust deep search agents draws on three lines of research: agentic web navigation, reinforcement learning for LLMs, and fine-grained reward design.

### Deep Search Agents

LLM-based agents that leverage external search tools to solve knowledge-intensive problems have evolved from prompt-based approaches (Yao et al., 2023; Wang et al., 2023) toward end-to-end trained systems. WebDancer constructs trajectory-level training data for autonomous information seeking (J. Wu et al., 2025), while WebSailor and WebSailor-V2 scale agent training with synthetic data and reinforcement learning (Li et al., 2025a,b). Search-R1 trains LLMs to interleave reasoning with search engine queries using outcome-based RL (Jin et al., 2025), DeepDive incorporates knowledge graphs and multi-turn RL (Lu et al., 2025), and several efforts target long-horizon search through asynchronous RL and web exploration (Gao et al., 2025; Liu et al., 2025). Zhao et al. (2025) repurpose synthetic data for fine-grained search agent supervision, and Kimi-researcher (2025) applies end-to-end RL for agentic capabilities. Evaluation is supported by benchmarks such as GAIA (Mialon et al., 2023), BrowseComp (Wei et al., 2025), and BrowseComp-ZH (Zhou et al., 2025). Despite these advances, existing RL-trained deep search agents predominantly rely on binary outcome rewards that indicate only whether the final answer is correct. Such coarse signals fail to capture whether the agent constructs complete evidence chains, correctly cites sources, or avoids shortcut exploitation—limitations that our citation-aware rubric reward framework directly addresses.

### Reinforcement Learning for LLMs

Reinforcement learning has become a cornerstone of LLM post-training (Lambert et al., 2024; DeepSeek-v3, 2025). Group Relative Policy Optimization (GRPO), introduced by DeepSeekMath, estimates advantages relative to group samples without a separate critic (Shao et al., 2024) and has been adopted in models such as GLM-4.5 (Zeng et al., 2025). Extensions for agentic settings include Group-in-Group Policy Optimization for multi-turn agent training (Feng et al., 2025) and RLAC, which introduces adversarial critics for free-form generation (M. Wu et al., 2025). However, these methods generally employ outcome-level reward signals that do not supervise intermediate reasoning quality. Unlike standard GRPO with outcome-only rewards, C-GRPO integrates citation-aware rubric rewards alongside outcome rewards, providing process-level feedback that promotes evidence-grounded reasoning.

### Rubric-Based Reward Design

Rewarding reasoning quality beyond final-answer correctness has gained traction as a means to improve LLM behavior. Rubrics as Rewards elicits fine-grained rubrics to provide reward signals in non-verifiable domains (Gunjal et al., 2025), and online rubric elicitation from pairwise comparisons offers a complementary approach to constructing evaluation criteria (Rezaei et al., 2025). While these methods demonstrate the value of rubric-based rewards, they have not been applied to multi-hop deep search, where rewards must additionally verify citation correctness and evidence chain connectivity. In contrast to generic rubric rewards, CaRR decomposes complex questions into single-hop rubrics that require agents to identify hidden entities, support them with correct citations, and construct complete evidence chains linking to the predicted answer. We detail this design in Section 3.

---

--- 以下为自查，不属于正文 ---

### Paragraph–Citation Mapping

| Paragraph | Topic | Claim | Citations | Bridge to User Idea |
|---|---|---|---|---|
| Deep Search Agents | Evolution of deep search agents from prompting to RL training | Existing RL-trained agents rely on binary outcome rewards that miss reasoning quality | Yao 2023; Wang 2023; J. Wu 2025; Li 2025a,b; Jin 2025; Lu 2025; Gao 2025; Liu 2025; Zhao 2025; Kimi-researcher 2025; Mialon 2023; Wei 2025; Zhou 2025 | Coarse rewards motivate CaRR's fine-grained, citation-aware design |
| RL for LLMs | GRPO and extensions for LLM post-training | Standard GRPO uses outcome-only rewards without process-level supervision | Lambert 2024; DeepSeek-v3 2025; Shao 2024; Zeng 2025; Feng 2025; M. Wu 2025 | C-GRPO extends GRPO with rubric rewards for evidence-grounded reasoning |
| Rubric-Based Rewards | Fine-grained rubric rewards beyond binary outcomes | Rubric rewards exist but haven't been applied to multi-hop search with citation verification | Gunjal 2025; Rezaei 2025 | CaRR adapts rubrics to deep search with single-hop decomposition + citation checking → transitions to Method (Section 3) |

### Needs User Confirmation

- Section number reference ("Section 3") — adjust to match actual paper structure.
- Whether to cite DeepSeek-v3 and Kimi-researcher with fuller bibliographic entries (candidates list has incomplete metadata for both).
- Whether Wang et al. (2023) survey is the intended "Wang et al., 2024" cited in the introduction; if a different Wang et al. paper is meant, the citation should be corrected.

### Claim–Citation Audit

| Claim | Strength | Evidence |
|---|---|---|
| "existing RL-trained deep search agents predominantly rely on binary outcome rewards" | Strong, central | Supported by Search-R1 (Jin 2025), DeepDive (Lu 2025), WebSailor (Li 2025) descriptions; however, a direct statement from


================================================================================

# keg_06 — LongBench- A Bilingual, Multitask Benchmark for Long Context Understanding

## ① Ground Truth（原文 Related Work）

```text
Related Work
Long Context Modeling Techniques. We first
discuss some popular lines of methods that aim to
tackle long context understanding. These studies
are mainly aimed at solving two key challenges
in long text modeling, including the high runtime
overhead on longer context, and the catastrophic
forgetting phenomenon when processing long se-
quence. A series of studies focus on how to make
Transformers more efficient and unforgetful (Tay
et al., 2022), with designs such as sparse and effi-
cient computation (Child et al., 2019; Kitaev et al.,
2020; Beltagy et al., 2020; Zaheer et al., 2020;
Wang et al., 2020; Fedus et al., 2022; Ding et al.,
2023), recurrent and memory modules (Dai et al.,
2019; Rae et al., 2020; Wu et al., 2022; Martins
et al., 2022; Bulatov et al., 2022; Orvieto et al.,
2023; Liang et al., 2023; Zhou et al., 2023). More
recently, several methods (Press et al., 2022; Sun
et al., 2022; Chen et al., 2023) have been proposed
to enable length extrapolation of Transformers, and
have been adopted in the training process of long
context LLMs such as ChatGLM2-32k (Zeng et al.,
2023) and LongChat-32k (Li et al., 2023).
Evaluation for Long Context Understanding.
Many previous works on long text modeling rely
on the perplexity metric for evaluation (Beltagy
et al., 2020; Roy et al., 2021; Press et al., 2022).
However, as suggested in (Sun et al., 2021), the
perplexity metric may not necessarily reflect the
model’s performance on sequence-level tasks in
real applications Meanwhile, some works assess
long text modeling through artificial tasks such as
retrieval (Tay et al., 2021; Chen et al., 2023; Li
et al., 2023), which may also fall short in mirroring
real-world scenarios.
Concurrently, ZeroSCROLLS (Shaham et al.,
2022, 2023) and L-Eval (An et al., 2023) are pro-
posed as evaluation benchmarks for long text mod-
eling. Nonetheless, they encompass a restricted
range of task types, thereby limiting the diversity of
long text modeling patterns required in the bench-
3120

marks, and consequently, the comprehensiveness of
the evaluation results. Recently, AgentBench (Liu
et al., 2023c) also mentions the challenge of LLM-
as-Agent’s handling long interaction trajectories,
but fails to incorporate it as a dedicated evaluation
dimension. In contrast, LongBench includes six
major task categories, with each category featur-
ing sequences of varying lengths, languages, and
domains. We believe it provides a more holistic
evaluation of long text modeling ability of large
language models across a spectrum of lengths, dis-
tributions, as well as long dependency patterns.
```

## ② OLD 生成（改 skill 前）

`- finish=`stop` | 90.6s | gen=2447 chars | S2 candidates=169 (refs=69 / cits=100)`

## Related Work

### Long Context Modeling

Approaches to extending LLM' context windows fall into several lines. Positional interpolation and length-extrapolation techniques allow models trained on short sequences to generalize to longer inputs (Press et al., 2021; Sun et al., 2022; Chen et al., 2023). Sparse and conditional attention mechanisms reduce the quadratic cost of standard self-attention, enabling sequences up to billions of tokens (Ding et al., 2023; Ainslie et al., 2023; Mohtashami et al., 2023). Recurrent memory architectures compress past context into fixed-size states, offering an alternative path to near-unlimited context length (Wu et al., 2022; Bulatov et al., 2022, 2023; Zhou et al., 2023; Orvieto et al., 2023). Retrieval-augmented methods sidestep the context window limitation by fetching relevant passages from an external datastore (Borgeaud et al., 2021; Izacard et al., 2022). Despite this rapid methodological progress, systematic evaluation of whether these techniques translate to genuine long context understanding remains underexplored, motivating the need for a comprehensive benchmark.

### Evaluation Benchmarks

A rich set of multi-task benchmarks has been established for short-context evaluation (Srivastava et al., 2022; Chen et al., 2021), and individual long-text datasets have been proposed for specific tasks such as multi-hop question answering (Trivedi et al., 2021; Dasigi et al., 2021), meeting summarization (Wu et al., 2023), and repository-level code completion (Liu et al., 2023; Guo et al., 2023; Zheng et al., 2023). Several benchmarks have begun targeting long context more directly. SCROLLS (Shaham et al., 2022) and its zero-shot variant ZeroSCROLLS (Shaham et al., 2023) standardize evaluation across English long-text tasks, while L-Eval (An et al., 2023) assembles a collection of English datasets for long-context language models. However, these benchmarks are exclusively English and cover limited task types. Furthermore, analyses such as Lost in the Middle (Liu et al., 2023) and Sun et al. (2021) reveal that models often fail to effectively utilize information within long contexts, underscoring the need for more rigorous multi-task evaluation. LongBench addresses these gaps by introducing a bilingual benchmark spanning six task categories in both English and Chinese, enabling comprehensive assessment of long context understanding across diverse application scenarios.

## ③ NEW 生成（改 skill 后，v2）

`- finish=`stop` | 108.7s | gen=4737 chars | S2 candidates=169 (refs=69 / cits=100)`

## Related Work

### Long Context Modeling

Approaches to extending LLMs' long context capabilities fall into several lines. Position encoding methods such as linear bias attention (Press et al., 2021), length-extrapolatable transformers (Sun et al., 2022), and positional interpolation (Chen et al., 2023) enable models to handle sequences beyond their training length. Sparse and efficient attention mechanisms reduce the quadratic cost of self-attention over long sequences (Ding et al., 2023; Mohtashami et al., 2023; Ainslie et al., 2023). Memory-based approaches equip models with recurrent or external memory to store and retrieve information across long ranges (Bulatov et al., 2022; Bulatov et al., 2023; Wu et al., 2022; Zhou et al., 2023). Retrieval-augmented methods offer an alternative by fetching relevant passages from external corpora (Izacard et al., 2021; Borgeaud et al., 2021; Izacard et al., 2022), while hybrid architectures revisit recurrent designs for long-sequence modeling (Orvieto et al., 2023). Despite these advances, studies have shown that models may not effectively utilize long-range context even when it is available (Sun et al., 2021; Liu et al., 2023), underscoring the need for systematic evaluation across diverse long-context tasks.

### Evaluation Benchmarks

General-purpose LLM benchmarks such as BIG-bench (Srivastava et al., 2022), HumanEval (Chen et al., 2021), and domain-specific datasets like MuSiQue (Trivedi et al., 2021) and QASPER (Dasigi et al., 2021) provide comprehensive evaluation for short-context scenarios but do not specifically target long context understanding. Several benchmarks have begun to address this gap. SCROLLS (Shaham et al., 2022) and its zero-shot variant ZeroSCROLLS (Shaham et al., 2023) standardize comparison over long English texts across summarization and QA tasks. L-Eval (An et al., 2023) further institutes standardized evaluation for long-context models with a focus on English. However, these benchmarks are limited to English and do not cover code completion or few-shot learning in long-context settings. Additionally, task-specific datasets such as RepoBench (Liu et al., 2023) for repository-level code completion and VCSUM (Wu et al., 2023) for Chinese meeting summarization address individual long-context scenarios but lack a unified evaluation framework. LongBench addresses these limitations by providing the first bilingual, multi-task benchmark spanning six task categories in both English and Chinese, enabling comprehensive and standardized evaluation of long context understanding capabilities.

---

--- 以下为自查，不属于正文 ---

**Paragraph–Citation Mapping**

| Paragraph | Topic | Claim | Citations | Bridge to LongBench |
|---|---|---|---|---|
| Long Context Modeling | Methods for extending LLM context length | Progress in long context modeling is substantial, but models still struggle to use long context effectively | Press et al., 2021; Sun et al., 2022; Chen et al., 2023; Ding et al., 2023; Mohtashami et al., 2023; Ainslie et al., 2023; Bulatov et al., 2022; Bulatov et al., 2023; Wu et al., 2022; Zhou et al., 2023; Izacard et al., 2021; Borgeaud et al., 2021; Izacard et al., 2022; Orvieto et al., 2023; Sun et al., 2021; Liu et al., 2023 | Methods exist but lack rigorous multi-task evaluation → motivates LongBench |
| Evaluation Benchmarks | Existing long-context and general benchmarks | Prior long-context benchmarks are English-only, cover fewer tasks, and lack bilingual evaluation | Srivastava et al., 2022; Chen et al., 2021; Trivedi et al., 2021; Dasigi et al., 2021; Shaham et al., 2022; Shaham et al., 2023; An et al., 2023; Liu et al., 2023; Wu et al., 2023 | LongBench fills the gap with bilingual, multi-task coverage including code completion |

**需要用户补充的本文方法细节**

- 无。LongBench 作为 benchmark 论文，其贡献（双语、6 类任务、21 个数据集）已在 abstract/introduction 中充分说明，Related Work 定位清晰。

**Claim–Citation Audit**

| Claim | Strength | Evidence |
|---|---|---|
| "models may not effectively utilize long-range context even when it is available" | Strong,综合性 | Supported by (Sun et al., 2021; Liu et al., 2023) — both directly study this phenomenon |
| "these benchmarks are limited to English and do not cover code completion or few-shot learning" | Strong,直接对比竞品 | Verified: SCROLLS, ZeroSCROLLS, L-Eval are English-only and do not include code completion or few-shot tasks |
| "task-specific datasets … lack a unified evaluation framework" | Moderate | RepoBench and VCSUM are indeed single-task; claim is reasonable but could be softened if reviewers push back |
| "the first bilingual, multi-task benchmark" | Strong,核心定位 | Consistent with paper's own claim; no competing bilingual long-context benchmark found among candidates |


================================================================================

# keg_08 — SEAKR- Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation

## ① Ground Truth（原文 Related Work）

```text
Related Work
We formally define and introduce works related to
SEAKR, including retrieval augmented generation
and analyzing LLMs through their internal states.
2.1
Retrieval Augmented Generation
Retrieval augmented generation (RAG) system
typically comprises a search engine for knowledge
retrieval and a Large Language Model (LLM) for
answer generation (Khandelwal et al., 2019; Guu
et al., 2020; Lewis et al., 2020; Borgeaud et al.,
2022; Ram et al., 2023; Shi et al., 2023). Given a
user-posed question, RAG first searches for rele-
vant knowledge snippets using the search engine
and then generates the answer via machine reading
comprehension (Chen et al., 2017).
Adaptive retrieval augmented generation dy-
namically determines whether LLMs require re-
trieved knowledge, thereby reducing the adverse ef-
fect of inaccurately retrieved information. FLARE
(Jiang et al., 2023) and DRAGIN (Su et al., 2024)
activate the search engine when LLMs output to-
kens with low probability. Self-RAG (Asai et al.,
2023) and Wang et al. (2024) prompt LLMs to
decide on retrieval. Self-knowledge guided gen-
eration (Wang et al., 2023) trains a classification
model to judge the factuality of model generation.
Existing adaptive retrieval methods mainly face
two challenges. 1) To decide when to retrieve,
it is superficial to have the decision of retrieval
solely on the output of LLM. However, the re-
trieval decision made by LLMs is still at risk of
hallucination, which potentially does not reliably
indicate the actual knowledge sufficiency (Yona
et al., 2024). Furthermore, LLMs have the ten-
dency to confidently produce incorrect contents
even when correct knowledge is missing from their
parameters (Huang et al., 2023; Xu et al., 2024).
2) To integrate retrieved knowledge, these attempts
rely on the correctness of search engine returned
knowledge, neglecting to re-rank multiple retrieved
knowledge and optimize the reasoning paths.
Retrieval augmented reasoning integrates the
reasoning capabilities of LLMs into the RAG
framework to solve complex questions. IRCoT
(Trivedi et al., 2022) implements retrieval aug-
mentation within multi-step chain-of-thought (CoT,
Wei et al., 2022) reasoning processes, which is
adopted by many following works (Su et al., 2024;
Jeong et al., 2024). ProbTree (Cao et al., 2023)
decomposes complex questions into sub-questions,
27023

Self-aware Retrieval
Legends
𝑆(⋅)
LLM(⋅)
𝑈(⋅)
Self-aware Uncertainty Extraction
𝒌Samples
𝑳−𝒍Transformer Decoder Layers
𝒍Transformer Decoder Layers
⟨IN⟩2
⟨IN⟩3
⟨OUT⟩2
⋯
⟨EOS⟩
⋯
⟨IN⟩1
⟨IN⟩2
⋯
⟨OUT⟩1
⋯
⟨OUT⟩m
Gram
Determinant
⋯
⋯
Self-aware
Uncertainty
⋯
𝑈(𝐜)
Self-aware Re-ranking
Invoke Retrieval
Query generation
Pseudo
Generation
Rationale
Generation
Question 𝐪
Rationale Buffer 𝑅
Knowledge
Buffer 𝐾
?
𝐪
𝑅
𝐪
𝑅
𝐪
𝑅
Knowledge Buffer 𝐾
+
+
+
+
+
+
𝑈𝐜↓
𝑈𝐜↑
𝑈(𝐜) ↑
Self-aware Reasoning
Rationale Buffer
Knowledge Buffer
Prompt
Template
So the 
answer is
Prompt
Template
Read and 
Answer 𝑞
The final answer is …
𝑈𝐜↓
𝑈(𝐜) ↑
𝐜𝒓
𝐜"
𝐪𝐫𝐲
𝐫
𝐤
Figure 2: The overall framework of SEAKR.
which are solved using RAG before being aggre-
gated into the final answer.
2.2
Self-awareness in Internal States of LLMs
Most of the mainstream LLMs are stacks of Trans-
former (Vaswani et al., 2017) decoders. To pre-
dict the next token, without losing generality,
the ith layer processes the hidden representation
H(l−1) from its previous layer according to the
formula: H(l) = FFN
 Attn
 H(l−1)
, where
Attn(·) denotes attention sub-layer, FFN(·) is the
feed-forward sub-layer.
Many works (Meng et al., 2022; Li et al., 2022;
Gurnee and Tegmark, 2023; Zou et al., 2023)
show that the hidden representations H(l) entail
non-trivial information about the internal states of
LLMs. These internal states are capable of being
used to detect hallucinated generations from LLMs.
One direct way is to train a factuality classifier
with internal states as input (Kadavath et al., 2022;
Azaria and Mitchell, 2023; Chen et al., 2023b;
Zhang et al., 2024).
```

## ② OLD 生成（改 skill 前）

`- finish=`stop` | 42.2s | gen=3354 chars | S2 candidates=97 (refs=51 / cits=46)`

## Related Work

### Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) mitigates hallucination in large language models by incorporating external knowledge into the generation context (Lewis et al., 2020; Gao et al., 2023). Early approaches retrieve passages via dense retrieval (Karpukhin et al., 2020; Guu et al., 2020) and integrate them through in-context injection (Ram et al., 2023; Shi et al., 2023) or interleaved retrieval with chain-of-thought reasoning (Trivedi et al., 2022; Cao et al., 2023). While effective, these methods retrieve for every query regardless of whether the LLM already possesses sufficient parametric knowledge. This indiscriminate retrieval is both inefficient and potentially harmful, as retrieved documents may be noisy or conflicting, misleading the model when it could otherwise answer correctly (Mallen et al., 2022; Xie et al., 2023). This limitation motivates adaptive retrieval strategies that dynamically decide when external knowledge is needed.

### Adaptive Retrieval

Adaptive retrieval methods dynamically determine whether to invoke retrieval based on the model's need for external information. Self-RAG (Asai et al., 2023) trains the LLM to generate reflection tokens that control retrieval invocation and critique retrieved passages. Adaptive-RAG (Jeong et al., 2024) trains a classifier to predict query complexity and select appropriate retrieval strategies accordingly. Wang et al. (2024) leverage missing information detection to guide retrieval decisions. However, these approaches rely on external classifiers or verbalized self-assessment, which may not faithfully reflect the model's intrinsic uncertainty. Indeed, LLMs have been shown to struggle with faithfully expressing their uncertainty through text (Yona et al., 2024) and cannot reliably self-correct reasoning errors without external feedback (Huang et al., 2023). In contrast, SEAKR extracts self-aware uncertainty directly from the LLM's internal states, providing a more faithful signal for adaptive retrieval decisions, knowledge re-ranking, and reasoning strategy selection.

### LLM Internal States and Uncertainty Estimation

A growing body of work demonstrates that LLM internal states retain rich information about the model's knowledge and reliability. Studies show that hidden states can detect hallucinations (Chen et al., 2024; Azaria et al., 2023), identify non-factual content (Zhang et al., 2024), and characterize knowledge boundaries (Yin et al., 2024). Representation engineering further reveals that internal activations can be probed for high-level model behaviors (Zou et al., 2023; Li et al., 2022). On the uncertainty side, LLMs exhibit partial calibration in assessing their own knowledge (Kadavath et al., 2022; Zhu et al., 2023), and uncertainty estimation methods from structured prediction provide theoretical foundations for quantifying model confidence (Malinin et al., 2021). Despite these advances, prior work has primarily used internal states for post-hoc hallucination detection or evaluation, rather than as a proactive signal to drive retrieval decisions. SEAKR bridges this gap by leveraging self-aware uncertainty from internal states to jointly determine when to retrieve, how to integrate retrieved knowledge, and which reasoning strategy to adopt for complex multi-step tasks.

## ③ NEW 生成（改 skill 后，v2）

`- finish=`stop` | 168.2s | gen=7005 chars | S2 candidates=97 (refs=51 / cits=46)`

SEAKR draws on three lines of research: adaptive retrieval-augmented generation, hallucination detection through LLM internal states, and LLM self-awareness and uncertainty estimation.

## Retrieval-Augmented Generation and Adaptive Retrieval

RAG mitigates hallucination by grounding generation in externally retrieved documents (Lewis et al., 2020; Guu et al., 2020; Karpukhin et al., 2020; Gao et al., 2023). Standard RAG systems retrieve passages for every query, integrating them via in-context concatenation (Ram et al., 2023; Shi et al., 2023) or interleaved retrieval with chain-of-thought reasoning (Trivedi et al., 2022; Wei et al., 2022). However, unconditional retrieval can introduce noise or conflicting evidence when the model already possesses sufficient parametric knowledge (Mallen et al., 2022; Xie et al., 2023). Adaptive retrieval addresses this issue by dynamically deciding whether external knowledge is needed. Self-RAG fine-tunes a language model to produce reflection tokens that control retrieval invocation and passage critique (Asai et al., 2023). Adaptive-RAG trains a classifier to route queries by complexity to different retrieval strategies (Jeong et al., 2024), while Wang et al. (2024) leverage the model's perceived missing information to guide retrieval. Unlike these approaches that rely on external classifiers, fine-tuned reflection modules, or verbalized self-assessment, SEAKR derives retrieval decisions directly from the LLM's internal states without additional training.

## LLM Internal States for Hallucination Detection

A growing body of work shows that LLM internal states encode signals predictive of factual correctness. Hidden-state classifiers can detect when a model produces falsehoods (Azaria et al., 2023; Chen et al., 2024), and representation engineering demonstrates that concepts such as truthfulness are decodable from activation patterns (Zou et al., 2023). Probe-based methods identify non-factual content through offline consistency checking (Zhang et al., 2024), and mechanistic interpretability studies have localized factual associations within specific model components (Meng et al., 2022; Li et al., 2022). Energy-based approaches have also been explored for out-of-distribution detection in neural networks (Liu et al., 2020). While these works establish that internal states carry reliable signals about factual correctness, they focus on post-hoc detection rather than proactively guiding retrieval. SEAKR bridges this gap by using internal-state uncertainty to drive when to retrieve, how to rerank retrieved passages, and which reasoning strategy to adopt for complex multi-step questions (Ho et al., 2020; Ferguson et al., 2020).

## LLM Self-Awareness and Uncertainty Estimation

Assessing whether LLMs can faithfully gauge their own knowledge is fundamental to adaptive retrieval. Kadavath et al. (2022) find that language models can largely self-assess their knowledge through external elicitation, and formal uncertainty estimation methods provide token-level confidence measures for autoregressive models (Malinin et al., 2021). However, verbalized uncertainty does not always faithfully reflect intrinsic uncertainty (Yona et al., 2024), and calibration studies reveal systematic misalignment between model confidence and accuracy (Zhu et al., 2023). Benchmarking efforts further show that LLMs struggle to recognize their knowledge boundaries (Yin et al., 2024), self-correction without external feedback remains unreliable (Huang et al., 2023), and models often fail to resist misleading retrieved context (Xie et al., 2023). These findings suggest that surface-level confidence is insufficient for reliable retrieval decisions. SEAKR addresses this by extracting self-aware uncertainty directly from internal representations, providing a more faithful signal for detecting when the model exceeds its knowledge boundary. This uncertainty then serves as the unified criterion for retrieval invocation, passage reranking, and reasoning strategy selection, which we detail in the following section.

--- 以下为自查，不属于正文 ---

## Paragraph–Citation Mapping

| Paragraph | Topic | Key Citations |
|---|---|---|
| §1 RAG & Adaptive Retrieval | From standard RAG to adaptive retrieval; positioning against closest competitors | Lewis et al., 2020; Guu et al., 2020; Karpukhin et al., 2020; Gao et al., 2023; Ram et al., 2023; Shi et al., 2023; Trivedi et al., 2022; Wei et al., 2022; Mallen et al., 2022; Xie et al., 2023; **Asai et al., 2023; Jeong et al., 2024; Wang et al., 2024** (closest works) |
| §2 Internal States for Hallucination Detection | Internal states encode factual-correctness signals; gap between detection and retrieval guidance | Azaria et al., 2023; Chen et al., 2024; Zou et al., 2023; Zhang et al., 2024; Meng et al., 2022; Li et al., 2022; Liu et al., 2020; Ho et al., 2020; Ferguson et al., 2020 |
| §3 Self-Awareness & Uncertainty | LLMs cannot faithfully self-assess via surface-level signals; motivates internal-state uncertainty | Kadavath et al., 2022; Malinin et al., 2021; Yona et al., 2024; Zhu et al., 2023; Yin et al., 2024; Huang et al., 2023; Xie et al., 2023 |

## Information Needed from User

- Whether SEAKR requires any probe training or calibration on internal states, or operates zero-shot — the claim "without additional training" in §1 needs verification.
- Whether the self-aware uncertainty is computed from a specific layer or aggregated across layers — relevant for precise positioning against Chen et al. (2024) and Azaria et al. (2023).
- Which reasoning strategies SEAKR selects among (e.g., single-step vs. multi-step CoT) — would strengthen the bridge in §2.

## Claim–Citation Audit

| Claim | Strength | Evidence |
|---|---|---|
| "Unlike these approaches that rely on external classifiers, fine-tuned reflection modules, or verbalized self-assessment, SEAKR derives retrieval decisions directly from internal states without additional training." | **Strong, central differentiator** | Supported by descriptions of Self-RAG (Asai et al., 2023), Adaptive-RAG (Jeong et al., 2024), and Wang et al. (2024). The "without additional training" portion **[需要核验]**. |
| "Verbalized uncertainty does not always faithfully reflect intrinsic uncertainty." | Strong | Directly supported by Yona et al. (2024). |
| "Internal states carry reliable signals about factual correctness." | Strong, comprehensive | Supported by multiple independent studies (Azaria et al., 2023; Chen et al., 2024; Zou et al., 2023; Zhang et al., 2024). |
| "Surface-level confidence is insufficient for reliable retrieval decisions." | Comprehensive synthesis | Inferred from Yona et al. (2024), Zhu et al. (2023), Yin et al., 2024, Huang et al. (2023). Reasonable inference but not directly stated by any single paper. |
| "Self-correction without external feedback remains unreliable." | Moderate | Supported by Huang et al. (2023), but scope (reasoning vs. factual) **[需要核验]** against SEAKR's use case. |
