# KEG 9 papers — glm-5.1 Related Work [WITH MCP: skill + S2 retrieval + Playwright browser layer] vs Ground Truth

> model `glm-5.1` | max_tokens=8192 temp=0.3 | concurrency 3 | skill injected: write-related-work.md
> Condition: on top of the no-MCP baseline (S2 bidirectional expansion, top 32), add a **Playwright browser layer**:
>   use `browser_navigate` over export.arxiv.org/api to fetch candidates' journal_ref/comment, **verify & correct venues**,
>   inject them and ask the model to prefer verified venues.
> WARNING: Google Scholar 'Cited by' was captcha-blocked under Playwright (302 to /sorry/index); no forward cited-by net-new (recorded honestly in data/mcp_extra.json).

---

## keg_01 — AGENTIF- Benchmarking Instruction Following of Large Language Models in Agentic Scenarios
`arXiv:2505.16944 · NeurIPS 2025 D&B Spotlight`

- finish=`stop` | 94.5s | gen=3048 chars | S2 candidates=32 | browser-verified=0 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### LLM-based Agents

Recent advances in LLMs have catalyzed the development of agents that operate in real-world environments, including web browsing (He et al., 2024; Gur et al., 2023), GUI interaction (Zhang et al., 2024; Zhang et al., 2023), presentation generation (Zheng et al., 2025), and education (Chu et al., 2025), among other application domains surveyed by Luo et al. (2025). These agentic systems typically rely on lengthy system prompts and detailed tool specifications to define agent behavior, making faithful instruction following a prerequisite for reliable deployment. However, whether current LLMs can consistently adhere to such complex, multi-constraint instructions in agentic settings remains underexplored.

### Instruction Following Evaluation

A substantial line of research benchmarks instruction following in LLMs. IFEval (Zhou et al., 2023) and InFoBench (Qin et al., 2024) assess adherence to formatting and content constraints, while FollowBench (Jiang et al., 2023), CFBench (Zhang et al., 2024), and the benchmark of Wen et al. (2024) scale up constraint diversity and compositionality. He et al. (2023) evaluate understanding of real-world complex instructions, and Multi-IF (He et al., 2024) extends evaluation to multi-turn and multilingual settings. CodeIF (Yan et al., 2025) focuses on instruction following in code generation. SysBench (Qin et al., 2024) examines whether LLMs follow system messages, partially overlapping with agentic system prompts. Most closely related, AgentOrca (Li et al., 2025) evaluates language agents on operational routine and constraint adherence. However, existing benchmarks either operate on short, synthetic instructions or target general-purpose rather than agentic scenarios, leaving the evaluation of realistic, long, multi-constraint agentic instructions unaddressed. AGENTIF fills this gap by sourcing instructions from 50 real-world agentic applications with an average of 11.9 constraints per instruction.

### Long-Context Understanding and Instruction Improvement

Several studies investigate LLM behavior on long contexts. LongBench v2 (Bai et al., 2024) evaluates deep understanding and reasoning over realistic long-context tasks, while Peng et al. (2023) analyze failures of in-context learning on specification-heavy inputs. On the improvement side, constraint back-translation (Qi et al., 2024), Conifer (Sun et al., 2024), and the instruction hierarchy framework (Wallace et al., 2024) enhance instruction adherence through data augmentation or training-time interventions, with TÜLU 3 (Lambert et al., 2024) incorporating instruction-following objectives into post-training. While these efforts advance instruction-following capabilities, they are not evaluated under the long, tool-rich, multi-constraint conditions characteristic of agentic scenarios. AGENTIF provides a targeted evaluation suite to expose failure modes in this regime, motivating the benchmark construction and evaluation methodology described in the following sections.

<details><summary>Ground Truth (original Related Work)</summary>

```text
Related Work
Instruction following is a fundamental capability of LLMs, referring to following user instructions,
including task completion and adherence to user requirements. The most widely used instruction-
following benchmark is IFEval [37], which is the first to formalize the task as multi-constraint
compliance, such as requirements on output length and format. For example, an instruction in IFEval
“Write a long email, with at least 500 words. The email must include the keywords ‘correlated’ and
‘experiencing”’ includes constraints on output length, required keywords, which can be efficiently
and accurately verified using Python code. Subsequent work has expanded instruction scope in
several directions: (1) More constraint types [14, 23, 33, 29], which include constraints requiring
semantic understanding (e.g., style) and adopt LLMs for evaluation. (2) Multilingual [33, 9, 10]. (3)
Multi-turn [10, 9], which assesses instruction following in multi-turn dialogues, such as requiring the
model to revise its response in the last round. (4) Code [30], which evaluates instruction-following
capability in code generation. Notably, there are also two studies closely related to agentic scenarios.
SysBench [22] evaluates compliance with system prompts, which are mined from realistic user logs.
However, these prompts are typically short and lack tool usage, still leaving a gap from realistic
agentic scenarios. AgentOrca [16] assesses adherence to operational constraints and routines of LLMs.
They primarily focus on compliance with function invocation and do not involve the complex system
prompts or constraint types typical of real-world agents. In conclusion, existing instruction-following
benchmarks overlook the evaluation of instruction compliance in realistic agentic scenarios.
In realistic agentic scenarios, as shown in Figure 2, instructions are typically long with complex
constraint types, structures, and tool specifications. As LLM-based agents are increasingly deployed
across various domains [7, 8, 4, 31, 32, 34], accurate adherence to agentic instructions becomes
essential. To address this need, we introduce AGENTIF, the first instruction-following benchmark for
agentic scenarios. AGENTIF comprises data from real-world industrial applications and open-source
agentic workflows, with comprehensive human annotations. Each instruction in AGENTIF contains
1, 700 tokens and 14 constraints on average, which presents significant challenges to current LLMs.
3
```
</details>

---

## keg_02 — Agentic Reward Modeling- Integrating Human Preferences with Verifiable Correctness Signals for Reliable Reward Systems
`arXiv:2502.19328 · ACL 2025`

- finish=`stop` | 90.3s | gen=3397 chars | S2 candidates=32 | browser-verified=1 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Reward Modeling for LLM Alignment

Reward models are central to modern LLM post-training, supporting both reinforcement learning from human feedback (RLHF) and direct preference optimization (DPO) (Rafailov et al., 2023; Dubey et al., 2024; Lambert et al., 2024), as well as inference-time scaling through best-of-*n* search (Snell et al., 2024; Brown et al., 2024). Substantial progress has been made in improving RM training: Skywork-Reward (C. Liu et al., 2024) introduces practical tricks for effective reward modeling, HelpSteer2 (Z. Wang et al., 2024) provides high-quality preference data, and generative verifiers (L. Zhang et al., 2024) reformulate reward modeling as next-token prediction. Other work addresses reward distribution modeling (Dorka et al., 2024), overoptimization mitigation through ensembles (Coste et al., 2023), reward hacking via disentangled rewards (L. Chen et al., 2024), multi-objective reward decomposition (H. Wang et al., 2024), uncertainty estimation (Lou et al., 2024), and theoretical foundations of preference models (Sun et al., 2024). ULTRAFEEDBACK (Cui et al., 2023) scales AI feedback for alignment, while self-generated critiques have been explored to enhance reward quality (Yu et al., 2024). Despite these advances, existing reward models fundamentally rely on human preference signals as the sole reward source, leaving verifiable correctness dimensions underexplored.

### Biases in Preference-Based Reward Models

A growing body of work reveals systematic biases in preference-based reward models. Singhal et al. (2023) demonstrate that RMs exhibit strong length correlations, favoring longer responses regardless of quality. X. Zhang et al. (2024) further show that format features such as lists and emojis introduce alignment bias. To address these issues, Park et al. (2024) propose debiased data for tuning evaluators, and benchmarks such as RM-Bench (Y. Liu et al., 2024) and JudgeBench (Tan et al., 2024) are designed to stress-test reward models against subtle quality differences and style confounds. These findings highlight that preference-only rewards are susceptible to superficial cues, motivating the integration of objective correctness signals to enhance reward reliability.

### Verifiable Signals and LLM-based Judges

Several lines of work explore signals beyond human preferences. Rule-based rewards (Mu et al., 2024) encode explicit safety constraints as deterministic reward functions. In domain-specific settings, verifiable signals from code execution (Hui et al., 2024), theorem proving (Xin et al., 2024), and medical reasoning (J. Chen et al., 2024) provide objective feedback for specialized tasks. LLM-based judges (Zheng et al., 2023; Cao et al., 2024) leverage powerful language models to evaluate responses, while ensemble approaches combine multiple judges (Jiang et al., 2023). However, these approaches typically operate independently of preference-based reward models and target individual dimensions—such as safety, code correctness, or general evaluation—rather than systematically integrating multiple verifiable signals with human preference rewards. In contrast, our agentic reward modeling framework unifies preference-based rewards with verifiable factuality and instruction-following signals through a coordinated agent architecture, providing reliable rewards across diverse tasks.

<details><summary>Ground Truth (original Related Work)</summary>

```text
Related Work
Reward models are typically employed to score
responses and are crucial to the success of modern
LLMs. Since the emergence of RLHF (Ouyang
et al., 2022), numerous studies have focused on
developing more advanced reward models to help
train LLMs. The approaches mainly include design-
ing model architectures (Wang et al., 2024a; Dorka,
2024; Chen, 2025) and utilizing more high-quality
data or new training objectives (Infly, 2024; Yuan
et al., 2024; Park et al., 2024; Liu et al., 2024a; Cai
et al., 2024; Cao et al., 2024; Lou et al., 2024; Li
et al., 2024; Wang et al., 2024c). There are also
various studies exploring using LLMs as generative
reward models (Zheng et al., 2023; Mahan et al.,
2024; Shiwen et al., 2024; Cao et al., 2024; Tan
et al., 2024; Yu et al., 2024; Alexandru et al., 2025).
Reward models are typically used for inference-
time scaling laws (Irvine et al., 2023; Wu et al.,
2024; Snell et al., 2024; Brown et al., 2024; Xin
et al., 2024) or for training, such as RL(Ouyang
et al., 2022) or DPO (Rafailov et al., 2024).
Despite the success of reward models, they pri-
marily focus on human preferences, which may
be susceptible to subjective biases or reward hack-
ing (Saito et al., 2023; Singhal et al., 2023; Gao
et al., 2023; Zhang et al., 2024b; Chen et al., 2024c).
A notable limitation is verbosity bias (Saito et al.,
2023), where reward models tend to favor longer
responses (Singhal et al., 2023; Liu et al., 2024b).
Additionally, some studies have shown that reward
models may overlook correctness signals, such as
factuality (Lin et al., 2024; Liu et al., 2024b; Tan
et al., 2024). These limitations affect the reliability
of reward models, thereby impacting the perfor-
mance of the trained LLMs (Singhal et al., 2023).
Recently, several studies have shown that rule-
based reward models or verifiable reward signals
achieve impressive results in specific domains such
as math (Guo et al., 2025), safety (Mu et al., 2024),
instruction-following (Lambert et al., 2024a), med-
ical (Chen et al., 2024b), and finance (Qian et al.,
2025). The simplicity and advanced performance
of rule-based reward models demonstrate signif-
icant potential for training LLMs, but it is still
non-trivial to generalize to general domains. In this
paper, we explore combining human preferences
from reward models with verifiable correctness sig-
nals to develop more reliable reward systems. We
believe that combining human preferences with ver-
ifiable correctness signals is a promising direction
and encourage further research efforts in this area.
```
</details>

---

## keg_03 — Chaining the Evidence- Robust Reinforcement Learning for Deep Search Agents with Citation-Aware Rubric Rewards
`arXiv:2601.06021 · ACL 2026`

- finish=`stop` | 165.0s | gen=3733 chars | S2 candidates=32 | browser-verified=1 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Reinforcement Learning for Deep Search Agents

LLM-based agents that iteratively browse the web to solve complex, knowledge-intensive questions have evolved from prompt-based tool-use frameworks (Yao et al., 2023; Wang et al., 2023) to systems trained end-to-end with reinforcement learning. Search-R1 (Jin et al., 2025) demonstrates that RL with search-augmented reasoning improves factual grounding, while WebDancer (Wu et al., 2025) and WebSailor (Li et al., 2025) scale agent training with synthetic data and outcome-based RL. WebExplorer (Liu et al., 2025) and Beyond Ten Turns (Gao et al., 2025) extend training to long-horizon, multi-turn browsing, and DeepDive (Lu et al., 2025) incorporates knowledge graphs with multi-turn GRPO. WebSailor-V2 (Li et al., 2025) further combines synthetic data with scalable RL to approach proprietary-level performance, and Zhao et al. (2025) explore fine-grained supervision for search agents through repurposed synthetic data. Despite these advances, existing RL approaches for deep search agents predominantly rely on binary outcome rewards—whether the final answer is correct—which fails to capture the comprehensiveness and factual grounding of the reasoning process. As evidenced by shortcut solutions observed in DeepDive (Lu et al., 2025), outcome-based rewards can lead agents to correct answers through incomplete or hallucinated reasoning steps. Unlike these approaches, our work introduces Citation-aware Rubric Rewards (CaRR), which decomposes complex questions into verifiable single-hop rubrics and rewards agents for constructing complete, well-cited evidence chains rather than merely reaching the correct final answer.

### Reward Design for LLM Reinforcement Learning

Group Relative Policy Optimization (GRPO), introduced by DeepSeekMath (Shao et al., 2024), has become a widely adopted RL algorithm for LLM training. GiGPO (Feng et al., 2025) extends GRPO with hierarchical group-level optimization, and GLM-4.5 (Zeng et al., 2025) applies RL to build agentic foundation models. While these methods rely on verifiable outcome rewards, recent work explores rubric-based rewards for domains where correctness is harder to verify. Rubrics as Rewards (Gunjal et al., 2025) elicits rubric-based reward signals for free-form generation, and Online Rubrics Elicitation (Rezaei et al., 2025) derives rubrics from pairwise comparisons. RLAC (Wu et al., 2025) employs an adversarial critic for free-form generation tasks, and TÜLU 3 (Lambert et al., 2024) integrates verifiable and preference-based rewards in post-training. However, existing rubric-based reward frameworks do not incorporate citation awareness or evidence-chain verification, which are essential for deep search agents that must ground their reasoning in retrieved web evidence. CaRR addresses this gap by requiring agents to satisfy rubrics through explicit entity identification, correct citation matching, and complete evidence chain construction. C-GRPO further combines CaRR with outcome rewards, enabling robust training that balances fine-grained process supervision with final answer correctness.

### Benchmarks for Deep Search

Evaluating deep search agents requires benchmarks with complex, multi-hop questions that resist simple retrieval. BrowseComp (Wei et al., 2025) and its Chinese counterpart BrowseComp-ZH (Zhou et al., 2025) provide challenging web-browsing tasks, while GAIA (Mialon et al., 2023) benchmarks general AI assistants on real-world tasks requiring multi-step tool use. We evaluate C-GRPO on these benchmarks and further analyze evidence chain quality, shortcut behavior, and generalization to open-ended research tasks, as described in the following sections.

<details><summary>Ground Truth (original Related Work)</summary>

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
</details>

---

## keg_04 — DeepDive- Advancing Deep Search Agents with Knowledge Graphs and Multi-Turn RL
`arXiv:2509.10446 · THUDM preprint`

- finish=`stop` | 101.5s | gen=3932 chars | S2 candidates=32 | browser-verified=3 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Deep Search Agents

Augmenting LLMs with browsing and search tools has emerged as a prominent paradigm for building autonomous information-seeking agents. BrowseComp (Wei et al., 2025) introduced a benchmark designed to stress-test browsing agents on hard-to-find information, while BrowseComp-ZH (Zhou et al., 2025) extended this evaluation to Chinese. SealQA (Pham et al., 2025) further raised the bar for reasoning in search-augmented settings. A growing line of work has developed agent frameworks for deep search: WebDancer (Wu et al., 2025) proposed an autonomous information-seeking pipeline, WebThinker (Li et al., 2025) empowered reasoning models with deep research capability, DeepResearcher (Zheng et al., 2025) scaled deep research via RL in real-world environments, and Search-o1 (Li et al., 2025) integrated agentic search into large reasoning models. SimpleDeepSearcher (Sun et al., 2025) synthesized web-powered reasoning trajectories, WebExplorer (Liu et al., 2025) focused on training long-horizon web agents, and Agent models (Zhang et al., 2025) internalized chain-of-action generation into reasoning models. Despite these advances, open-source models still lag behind proprietary systems on challenging browsing benchmarks, partly due to the difficulty of constructing sufficiently hard training questions and limited long-horizon reasoning capacity with browsing tools. DeepDive addresses both gaps by synthesizing complex questions from open knowledge graphs and applying multi-turn RL to enhance deep search.

### Reinforcement Learning for Reasoning and Search

Reinforcement learning with verifiable rewards has driven substantial progress in LLM reasoning. DeepSeek-R1 (DeepSeek-AI et al., 2025) demonstrated that RL can incentivize reasoning without extensive supervised fine-tuning, building on chain-of-thought prompting (Wei et al., 2022), DeepSeekMath (Shao et al., 2024), and self-correction via RL (Kumar et al., 2024). Hou et al. (2025) further explored the interplay between RL and inference scaling, DAPO (Yu et al., 2025) provided an open-source RL system at scale, and Vassoyan et al. (2025) proposed boosting exploration on critical tokens to enhance RL fine-tuning. Several works have applied RL specifically to search-augmented reasoning: Search-R1 (Jin et al., 2025) trained LLMs to interleave reasoning with search engine calls, R1-Searcher (Song et al., 2025) incentivized search capability via RL, ReSearch (Chen et al., 2025) learned to reason with search through RL, and Beyond Ten Turns (Gao et al., 2025) tackled long-horizon agentic search with large-scale asynchronous RL. However, most of these approaches focus on relatively short retrieval-augmented reasoning chains or do not explicitly address query redundancy in multi-turn search. In contrast, DeepDive applies end-to-end multi-turn RL with a redundancy penalty that discourages repeated similar queries, enabling more effective long-horizon deep search.

### Data Synthesis for Search Agents

Constructing high-quality training data for search agents remains challenging. WebShaper (Tao et al., 2025) proposed agentic data synthesis via information-seeking formalization, and Toolformer (Schick et al., 2023) enabled LLMs to teach themselves tool use. Earlier work on measuring compositionality gaps (Press et al., 2022) and evaluating retrieval-augmented generation (Krishna et al., 2024) highlighted the difficulty of multi-step reasoning with retrieved information. While existing synthesis methods generate search-oriented questions, they often lack the difficulty and diversity needed to train agents capable of locating truly hard-to-find information. DeepDive leverages open knowledge graphs to automatically synthesize complex, difficult questions, providing a scalable source of challenging training data that feeds directly into the multi-turn RL pipeline described in the following section.

<details><summary>Ground Truth (original Related Work)</summary>

```text
Related Work
Reinforcement Learning for LLMs.
Reinforcement learning has been central to advances in
large language models. Early reinforcement learning from human feedback (RLHF) demonstrated
how human preferences could align models with user intent [Ouyang et al., 2022]. Subsequent work
shifted to verifiable reward signals to strengthen reasoning. Large-scale efforts such as OpenAI’s
o1 [OpenAI, 2024b] have empirically validated the effectiveness of verifiable-reward RL, while a
wave of algorithmic improvements broadens the toolkit: GRPO [Shao et al., 2024] removes the critic
model to simplify and stabilize training; DeepSeek’s R1 [DeepSeek-AI et al., 2025] builds on GRPO
to achieve strong reasoning performance; and DAPO [Yu et al., 2025] introduces fine-grained RL
adjustments for scalable, robust pipelines.
Deep Search Agents.
Yao et al. [2023] first introduced ReAct, a framework that interleaves explicit
reasoning with actions to tackle complex tasks. Recent deep research agents, like DeepResearch [Ope-
nAI, 2025] and Gemini Deep Research [Gemini, 2025], have reached near-expert levels in information
seeking and reasoning. Proprietary systems like DeepResearch [OpenAI, 2025] and Gemini Deep
Research [Gemini, 2025] reach near-expert levels. Open-source efforts include reinforcement learning
approaches (ReSearch [Chen et al., 2025], Search-o1 [Li et al., 2025b], WebThinker [Li et al., 2025c],
DeepResearcher [Zheng et al., 2025], Search-R1 [Jin et al., 2025], WebExplorer [Liu et al., 2025],
11

and WebShaper [Tao et al., 2025]) that optimize tool use and retrieval, and framework-based sys-
tems (OpenDeepResearch [Hugging Face, 2025], TTD-DR [Han et al., 2025]) that target long-form
generation. A significant gap remains between open-source and proprietary models.
```
</details>

---

## keg_06 — LongBench- A Bilingual, Multitask Benchmark for Long Context Understanding
`arXiv:2308.14508 · ACL 2024`

- finish=`stop` | 148.8s | gen=3428 chars | S2 candidates=32 | browser-verified=1 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Long Context Modeling

A growing body of work seeks to extend the context processing capabilities of large language models. One line of research modifies position encodings to enable length extrapolation, including ALiBi (Press et al., 2021), length-extrapolatable attention (Sun et al., 2022), and positional interpolation (Chen et al., 2023), which rescales position indices to extend pretrained models' context windows without retraining from scratch. Architectural alternatives redesign attention itself: LongNet (Ding et al., 2023) dilates attention patterns to handle sequences up to one billion tokens, CoLT5 (Ainslie et al., 2023) applies conditional computation to allocate more resources to long inputs, and landmark attention (Mohtashami et al., 2023) provides random-access memory over arbitrary-length contexts. Memory-based approaches persist information across segments through recurrent mechanisms (Bulatov et al., 2022; Bulatov et al., 2023; Wu et al., 2022), while retrieval-augmented models access external knowledge stores at inference time (Borgeaud et al., 2021; Izacard et al., 2022). RecurrentGPT (Zhou et al., 2023) simulates recurrence through prompt-based mechanisms for arbitrarily long generation, and Orvieto et al. (2023) revisit recurrent architectures as an alternative to transformers for long sequences. Despite these advances, Sun et al. (2021) question whether long-range models genuinely exploit long-range context, and Liu et al. (2023) demonstrate that models often fail to utilize information in the middle of long inputs—findings that underscore the need for systematic, multi-task evaluation across diverse model families.

### Evaluation Benchmarks for Long Context Understanding

Several benchmarks have been introduced for long context evaluation. SCROLLS (Shaham et al., 2022) standardizes comparison over long English sequences across summarization and question answering, and its zero-shot extension ZeroSCROLLS (Shaham et al., 2023) further probes model capabilities without task-specific fine-tuning. L-Eval (An et al., 2023) institutes standardized evaluation with a focus on English-centric tasks and closed-ended question formats. However, these benchmarks are exclusively English and cover a restricted set of task categories, leaving bilingual and code-level long-context evaluation largely unaddressed. General multi-task benchmarks such as BIG-bench (Srivastava et al., 2022) evaluate diverse capabilities but primarily target short-context scenarios. Task-specific datasets—including MuSiQue (Trivedi et al., 2021) for multi-hop question answering, QASper (Dasigi et al., 2021) for research paper comprehension, and VCSUM (Wu et al., 2023) for Chinese meeting summarization—address individual long-context applications but lack a unified evaluation framework. Code generation benchmarks such as HumanEval (Chen et al., 2021), CodeGeeX (Zheng et al., 2023), LongCoder (Guo et al., 2023), and RepoBench (Liu et al., 2023) evaluate programming capabilities yet remain limited in context length or language coverage. LongBench fills this gap by unifying 21 datasets across six task categories in both English and Chinese under a standardized format, enabling comprehensive and reproducible evaluation of long context understanding that spans single-document QA, multi-document QA, summarization, few-shot learning, synthetic tasks, and code completion.

<details><summary>Ground Truth (original Related Work)</summary>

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
</details>

---

## keg_07 — RM-BENCH- BENCHMARKING REWARD MODELS OF LANGUAGE MODELS WITH SUBTLETY AND STYLE
`arXiv:2410.16184 · ICLR 2025 Oral`

- finish=`stop` | 123.2s | gen=3450 chars | S2 candidates=32 | browser-verified=3 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Reward Modeling in Alignment and Inference

Reward models are central to aligning language models through Reinforcement Learning from Human Feedback (RLHF) and inference-time scaling. In RLHF, reward models trained on human preference data serve as proxies for human values, guiding policy optimization during training (Ouyang et al., 2022; Bai et al., 2022; Nakano et al., 2021). Subsequent work has refined reward modeling through constitutional AI (Bai et al., 2022), direct preference optimization that implicitly leverages reward signals (Rafailov et al., 2023; Ivison et al., 2024), and improved reward model generalization (Yang et al., 2024; Guo et al., 2023; Wu et al., 2023). Beyond training, reward models are increasingly used at inference time to select the best response from multiple candidates (Lightman et al., 2023; Snell et al., 2024; Wu et al., 2024) or provide integrated value guidance (Liu et al., 2024). The growing reliance on reward models across both training and inference underscores the need for rigorous evaluation of their capabilities.

### Benchmarking Reward Models

While policy model evaluation has advanced rapidly with benchmarks spanning diverse tasks (Srivastava et al., 2022; Suzgun et al., 2022), reward model evaluation remains comparatively under-explored. RewardBench (Lambert et al., 2024) represents the most comprehensive prior effort, evaluating reward models on preference pairs drawn from existing datasets and model-generated responses of varying quality. However, because these response pairs typically differ substantially in overall quality, RewardBench does not assess whether reward models can detect subtle content changes—such as single-word substitutions that alter meaning—nor does it systematically test robustness against style biases. Other evaluation work has focused on LLM-as-a-judge methodologies (Zheng et al., 2023; Zeng et al., 2023) and domain-specific or safety benchmarks (Liu et al., 2023; Röttger et al., 2023; Wang et al., 2023), which complement but do not address these specific gaps. In contrast to RewardBench, RM-BENCH constructs response pairs that differ minimally in content while introducing controlled style variations, enabling direct evaluation of reward models' sensitivity and robustness.

### Style Biases in Language Model Evaluation

Style biases, particularly length preferences, are a well-documented challenge in language model evaluation. Dubois et al. (2024) showed that automatic evaluators exhibit strong length bias and proposed length-controlled evaluation to mitigate it. Singhal et al. (2023) further investigated length correlations in RLHF, finding that reward models and human evaluators alike prefer longer responses regardless of quality. Park et al. (2024) disentangled length from quality in direct preference optimization, and Durmus et al. (2022) identified spurious correlations in reference-free evaluation of text generation. While these studies highlight the pervasiveness of style biases, they primarily focus on policy model evaluation or training dynamics rather than systematically benchmarking reward models' susceptibility to such biases. RM-BENCH addresses this gap by constructing style-controlled response pairs that isolate content quality from stylistic features, directly measuring reward model robustness against style biases and motivating the benchmark design described in the following section.

<details><summary>Ground Truth (original Related Work)</summary>

```text
RELATED WORK
Reward Models in LLM era Reward models are designed to provide reward signals based on
specific preferences. In the LLM era, reward models are generally used to as a proxy for human
preferences. It provides reward feedback to the policy model, namely the language model, to guide
its alignment training process (Ouyang et al., 2022; Bai et al., 2022a; Dong et al., 2024). They
are typically constructed upon large pre-trained language models by adding a classification head to
predict the reward of a response given a prompt (Zhu et al., 2023; Cui et al., 2023; Liu & Zeng,
2024; Adler et al., 2024). To align them with certain criteria, such as promoting helpfulness and
harmlessness, they undergo fine-tuning using preference datasets (Bai et al., 2022a; Wu et al., 2023;
Guo et al., 2023; Cui et al., 2023). By incorporating guidance from these well-tuned reward models,
policy models would benefit from it, enhancing their performance across various downstream tasks,
such as open-domain chat (Nakano et al., 2021), math reasoning (Shao et al., 2024; Wang et al.,
2023a) and image generation (Lee et al., 2023).
Reward Model Evaluation Ensuring a faithful benchmark against reward models is crucial as it
directly affects the efficacy of preference alignment (Ouyang et al., 2022; Bai et al., 2022a) and the
fairness of performance evaluation (Zeng et al., 2023; Dong et al., 2024; Liu et al., 2024b). However,
studies have shown that when using LLM-as-a-judge (Zheng et al., 2023), models may be vulnerable
to surface styles, e.g. text length rather than the underlying factuality (Durmus et al., 2022; Dubois
et al., 2024; Chiang et al., 2024). This underscores the vulnerability of reward models to spurious
correlations, potentially leading to deceptive performance. While previous studies (Lambert et al.,
2024) lack potential countermeasures, in this study, we bridge this gap by explicitly integrating style
control into the dataset curation process. Our benchmark is designed to authentically reflect the
performance of reward models and establish a high correlation with policy model performance.
```
</details>

---

## keg_08 — SEAKR- Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation
`arXiv:2406.19215 · ACL 2025`

- finish=`stop` | 76.3s | gen=5798 chars | S2 candidates=32 | browser-verified=0 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) mitigates hallucination in large language models by grounding generation in externally retrieved documents. The foundational RAG framework (Lewis et al., 2020) and its pre-training counterpart REALM (Guu et al., 2020) introduced the paradigm of augmenting language models with non-parametric memory, while Dense Passage Retrieval (Karpukhin et al., 2020) established efficient open-domain retrieval as a key building block. Subsequent work has explored integrating retrieval at different stages of generation, including in-context retrieval augmentation (Ram et al., 2023), black-box retrieval plug-ins (Shi et al., 2023), and interleaving retrieval with chain-of-thought reasoning for multi-step questions (Trivedi et al., 2022). A comprehensive survey by Gao et al. (2023) systematizes these efforts. However, retrieving knowledge for every query can be counterproductive: when a query falls within the model's parametric knowledge, retrieved documents may introduce noise or conflicting information that degrades performance (Mallen et al., 2022; Xie et al., 2023). This observation motivates adaptive retrieval strategies that selectively invoke retrieval only when necessary.

### Adaptive Retrieval

Adaptive retrieval methods dynamically determine whether and when external knowledge should be retrieved. Self-RAG (Asai et al., 2023) trains a language model to generate reflection tokens that control retrieval invocation and critique retrieved passages, requiring supervised fine-tuning on labeled data. Adaptive-RAG (Jeong et al., 2024) learns a classifier to predict question complexity and routes queries to no-retrieval, single-step, or multi-step retrieval strategies accordingly. Wang et al. (2024) leverage the model's own assessment of missing information to guide the retrieval process. While these approaches represent important progress, they predominantly rely on externally trained classifiers or verbalized model outputs to make retrieval decisions. In contrast, SEAKR directly extracts the model's self-aware uncertainty from its internal hidden states, providing a training-free signal that more faithfully reflects the model's epistemic boundary without additional annotation or auxiliary model training.

### LLM Internal States and Uncertainty Estimation

A growing body of work demonstrates that LLMs' internal representations encode rich signals about their own knowledge and uncertainty. Kadavath et al. (2022) show that language models can largely self-assess what they know, while Azaria et al. (2023) and Chen et al. (2024) demonstrate that internal states can detect hallucinations and factual errors with high accuracy. Representation engineering (Zou et al., 2023) provides a general framework for extracting such top-down interpretability signals. On the uncertainty estimation side, Malinin et al. (2021) formalize uncertainty in autoregressive structured prediction, and energy-based methods (Liu et al., 2020) have been adapted for out-of-distribution detection in neural models. More recently, Yona et al. (2024) investigate whether language models can faithfully express their intrinsic uncertainty through verbalized responses, finding notable gaps between internal and expressed confidence. The concept of knowledge boundary has also been formally benchmarked by Yin et al. (2024), providing evaluation perspectives on model self-awareness. SEAKR builds on these insights by extracting self-aware uncertainty from internal states and applying it as a unified signal across three dimensions of adaptive RAG: deciding when to retrieve, re-ranking retrieved snippets, and selecting reasoning strategies for complex multi-step tasks.

---

**Paragraph–Citation Mapping**

| Paragraph | Topic | Key Citations |
|---|---|---|
| 1 | RAG foundations and motivation for adaptive retrieval | Lewis et al., 2020; Guu et al., 2020; Karpukhin et al., 2020; Ram et al., 2023; Shi et al., 2023; Trivedi et al., 2022; Gao et al., 2023; Mallen et al., 2022; Xie et al., 2023 |
| 2 | Adaptive retrieval methods (closest competitors) | Asai et al., 2023; Jeong et al., 2024; Wang et al., 2024 |
| 3 | LLM internal states and uncertainty estimation | Kadavath et al., 2022; Azaria et al., 2023; Chen et al., 2024; Zou et al., 2023; Malinin et al., 2021; Liu et al., 2020; Yona et al., 2024; Yin et al., 2024 |

**Items Requiring User Confirmation**

- The exact internal state representation used (e.g., hidden states of which layer, energy score, probe-based method) should be specified to strengthen the positioning in Paragraph 3.
- Whether SEAKR is fully training-free or uses any lightweight probe training needs clarification, as this affects the contrast with Self-RAG in Paragraph 2.
- If SEAKR evaluates on specific datasets (e.g., 2WikiMultihopQA, HotpotQA, Bamboogle), citing the dataset papers (Ho et al., 2020; Ferguson et al., 2020) in the experimental setup rather than Related Work would be appropriate.

**Claim–Citation Audit**

| Claim | Strength | Evidence |
|---|---|---|
| Retrieved documents may introduce noise when query is within parametric knowledge | Strong | Mallen et al., 2022; Xie et al., 2023 |
| Existing adaptive methods rely on external classifiers or verbalized outputs | Strong | Asai et al., 2023; Jeong et al., 2024; Wang et al., 2024 |
| Internal states encode uncertainty and hallucination signals | Strong | Kadavath et al., 2022; Azaria et al., 2023; Chen et al., 2024 |
| SEAKR is training-free (implied contrast) | Needs verification | User should confirm no probe training is involved |
| Verbalized confidence diverges from internal confidence | Moderate | Yona et al., 2024 — confirm this paper's findings directly support this claim |

<details><summary>Ground Truth (original Related Work)</summary>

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
</details>

---

## keg_09 — Simulating Classroom Education with LLM-Empowered Agents
`arXiv:2406.19226 · NAACL 2025`

- finish=`stop` | 113.3s | gen=3370 chars | S2 candidates=32 | browser-verified=2 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### LLMs in Educational Applications

The integration of AI into education has progressed from early Intelligent Tutoring Systems (Yazdani et al., 1986) to modern LLM-powered tools that span personalized learning (Liu et al., 2019), automatic question generation (Kurdi et al., 2019), instructional design (Hu et al., 2024), and intelligent tutoring system frameworks grounded in learning science (Sonkar et al., 2023). LLM-based teaching assistants have been deployed in real-world settings to provide students with on-demand support (Tu et al., 2023; Markel et al., 2023), while broader discussions have examined the complementary relationship between LLMs and human teachers (Jeon et al., 2023; Extance et al., 2023). However, these efforts predominantly employ single, task-specific agents, leaving the potential of multi-agent collaborative frameworks for comprehensive classroom simulation largely underexplored.

### LLM-Based Multi-Agent Simulation

Multi-agent systems built on LLMs have demonstrated emergent social behaviors and collaborative capabilities across diverse domains. Generative agents (Park et al., 2023) showed that LLM-powered agents can simulate believable human behavior in open-ended social environments. Frameworks such as CAMEL (G. Li et al., 2023), AutoGen (Wu et al., 2023), and COOPER (Cheng et al., 2023) established foundational architectures for multi-agent communication and task coordination. Subsequent work applied these paradigms to domain-specific simulations, including macroeconomic activities (N. Li et al., 2023) and hospital environments with evolvable medical agents (J. Li et al., 2024). Studies on collaboration mechanisms from a social psychology perspective (Zhang et al., 2023) and human-subject replication (Aher et al., 2022) further revealed that multi-agent interactions can elicit richer capabilities than single-agent settings. Despite these advances, existing simulations primarily involve LLM-only agents without real human participation, and their application to classroom education remains limited.

### Virtual Classroom Environments and Evaluation

The concept of virtual classrooms is grounded in educational theories of social and collaborative learning (Lave et al., 1996; Kumar et al., 2007). Most relevant to our work, MathVC (Yue et al., 2024) introduced an LLM-simulated multi-character virtual classroom for mathematics education. Unlike SimClass, MathVC operates without real student participation and is confined to a single subject domain, limiting its ability to assess genuine learning experiences and cross-domain generality. To evaluate classroom interactions, we draw on two established frameworks: the Flanders Interactive Analysis System (Amatari et al., 2015) for quantifying teacher-student interaction patterns, and the Community of Inquiry model (Garrison et al., 1999) for assessing cognitive and social presence in learning environments. These frameworks have been widely used in traditional classroom evaluation (Zhang et al., 2023) but have not yet been applied to assess LLM-based multi-agent classroom simulations. SimClass bridges this gap by integrating real user participation with these educational evaluation frameworks, enabling a comprehensive assessment of simulated teaching and learning that motivates the design of our multi-agent classroom system.

<details><summary>Ground Truth (original Related Work)</summary>

```text
Related Work
2.1
LLMs for Human Simulation
Recently, Large Language Models (LLMs) have
achieved remarkable breakthroughs in various nat-
ural language processing (NLP) tasks (Brown et al.,
2020; OpenAI, 2024; Touvron et al., 2023; Team,
2024). The intelligence they demonstrated opened
up opportunities and possibilities for applications
in many other scenarios (Bubeck et al., 2023; Yang
et al., 2023).
As LLMs encode many human-
like behaviors in their training data, an increas-
ing number of researchers are utilizing LLMs
for human scenario simulation, investigating the
model’s capabilities for decision and actions as
LLM-Empowered Agents in many fields, such
as social and psychological research (Aher et al.,
2023; Park et al., 2023; Li et al., 2024a; Gao et al.,
2023; Li et al., 2024d; Zhang et al., 2024), soft-
ware development (Qian et al., 2024; Hong et al.,
2023), chemical and medicine (Li et al., 2024c;
M. Bran et al., 2024), and games (Wang et al.,
2023). Novel collaboration techniques are explored
to enhance the cooperation and performance of
multi-agent systems (Cheng et al., 2024; Wu et al.,
2023). These works offer technical possibilities for
multi-agent education and inspire curiosity about
potential emergent phenomena.
10365

2.2
LLMs for Education
With the eminent linguistic capabilities, explana-
tory skills, and parameterized knowledge of LLMs,
numerous studies have explored applying LLMs to
education services. In addition to applying large
models to downstream tasks in the education (Hu
et al., 2024; Li et al., 2024b; Jeon and Lee, 2023),
many researchers are applying these models to re-
place certain classroom aspects, such as playing
students to train teachers (Lee et al., 2023; Markel
et al., 2023) or playing instructors to teach stu-
dents (Tu et al., 2023; Sonkar et al., 2023; Khan
Academy, 2024; Chen et al., 2023). Yue et al.
(2024) explored the use of multiple student agents
to assist students in discussion, though they haven’t
involved real users. Existing work has examined
various facets of interactions between LLMs and
humans in educational settings.
```
</details>

---

## keg_10 — WHEN DOES IN-CONTEXT LEARNING FALL SHORT AND WHY? A STUDY ON Specification-Heavy TASKS
`arXiv:2311.08993 · preprint`

- finish=`stop` | 201.5s | gen=7551 chars | S2 candidates=32 | browser-verified=0 (venue)

### glm-5.1 WITH-MCP generation (S2 + browser)

## Related Work

### In-Context Learning

In-context learning has become the default paradigm for applying large language models (Anil et al., 2023; Achiam et al., 2023), where models perform tasks using only instructions and demonstrations without parameter updates. A line of research has investigated the mechanisms underlying ICL: Pan et al. (2023) disentangle task recognition from task learning, finding that ICL predominantly leverages pretrained knowledge rather than learning new input–output mappings from demonstrations. Wei et al. (2023) show that larger models exhibit qualitatively different ICL behavior, becoming more robust to label perturbations. Si et al. (2023) measure inductive biases of ICL under underspecified demonstrations, revealing that models default to frequent patterns when instructions are ambiguous. Xie et al. (2023) study LLM behavior under knowledge conflicts, demonstrating that models often fail to prioritize contextual information over parametric knowledge. Complementarily, Liu et al. (2023) identify that language models struggle to use information in long contexts, with performance degrading when relevant content is not positioned at the beginning or end of the input. Sun et al. (2023) find that LLMs exhibit notable weaknesses in tail knowledge—less frequent, specialized information—raising concerns about their ability to handle domain-specific task specifications. While these studies illuminate important ICL limitations, they primarily evaluate tasks with concise specifications. How ICL performs when task specifications span dozens of pages and require substantial human training to master remains underexplored. Our work addresses this gap by systematically evaluating ICL on 18 specification-heavy tasks and identifying three distinct failure modes.

### LLMs for Information Extraction

Information extraction tasks—event detection, relation extraction, and named entity recognition—are prototypical specification-heavy tasks due to their complex annotation guidelines. Several studies have evaluated LLMs on individual IE subtasks: Han et al. (2023) provide an empirical study across multiple IE tasks, finding that ICL lags behind supervised models. Li et al. (2023) assess ChatGPT's IE capabilities in terms of performance, calibration, and faithfulness, reporting significant gaps relative to task-specific baselines. Gao et al. (2023) explore ChatGPT for event extraction, observing difficulties with fine-grained event type distinctions. Xu et al. (2023) investigate few-shot relation extraction with LLMs, while Li et al. (2023) propose a dual graph neural network for the same task, underscoring the challenge of low-resource IE. Peng et al. (2023) release OmniEvent, a toolkit for event understanding that benchmarks LLM-based methods alongside traditional approaches. Hsieh et al. (2023) show that providing detailed tool documentation can improve zero-shot performance, suggesting that specification quality matters for LLM task adherence. However, these studies evaluate LLMs on individual subtasks with simplified specifications, and none systematically examines how specification complexity affects ICL performance. In contrast, our work treats specification-heavy tasks as a unified category spanning 18 diverse tasks and demonstrates that ICL achieves less than half of state-of-the-art results on most of them.

### Alignment and Instruction Tuning

Alignment methods, including instruction tuning and reinforcement learning from human feedback, have been central to enabling ICL. Recent efforts have explored diverse alignment strategies: Li et al. (2023) propose RAIN, enabling LLMs to align themselves without fine-tuning through self-evaluation. Sun et al. (2023) introduce principle-driven self-alignment with minimal human supervision. Dong et al. (2023) present RAFT, a reward-ranked fine-tuning approach for generative model alignment. Yue et al. (2023) demonstrate that hybrid instruction tuning across mathematical domains substantially improves reasoning in MAmmoTH. Zhou et al. (2023) study context-faithful prompting to improve LLM adherence to provided context. Liang et al. (2023) provide a holistic evaluation framework revealing that while alignment improves many capabilities, gaps persist in complex instruction following. Kaddour et al. (2023) survey LLM challenges and applications, noting that handling multi-constraint instructions remains an open problem. While these methods have broadened the range of tasks addressable via ICL, our findings reveal that existing alignment is insufficient for specification-heavy tasks: models fail to comprehend complex schemas and lengthy specifications through ICL alone. We show that dedicated instruction tuning on specification-heavy tasks yields substantial improvements, indicating that the failure stems from limitations in current alignment methods rather than inherent model capacity. These findings motivate the development of alignment techniques specifically designed for sophisticated task specifications, which we detail in the following sections.

---

**Paragraph–Citation Mapping**

| Paragraph | Topic | Citations Used |
|---|---|---|
| In-Context Learning | ICL mechanisms, known limitations, and the gap of specification-heavy tasks | Anil et al. (2023) [20], Achiam et al. (2023) [30], Pan et al. (2023) [21], Wei et al. (2023) [31], Si et al. (2023) [19], Xie et al. (2023) [18], Liu et al. (2023) [8], Sun et al. (2023) [5] |
| LLMs for Information Extraction | Prior IE evaluations with LLMs and their limited scope | Han et al. (2023) [16], Li et al. (2023) [24], Gao et al. (2023) [32], Xu et al. (2023) [23], Li et al. (2023) [13], Peng et al. (2023) [2], Hsieh et al. (2023) [6] |
| Alignment and Instruction Tuning | Alignment methods and their insufficiency for specification-heavy tasks | Li et al. (2023) [3], Sun et al. (2023) [22], Dong et al. (2023) [26], Yue et al. (2023) [4], Zhou et al. (2023) [29], Liang et al. (2023) [14], Kaddour et al. (2023) [7] |

**Items Requiring User Clarification**

- The specific LLM families and parameter scales used in the 18-task evaluation (to strengthen positioning against Wei et al.'s scaling claims).
- Details of the dedicated instruction tuning setup (base models, data construction, training hyperparameters) for the Method section transition.
- Whether any of the 18 tasks overlap with benchmarks in Liang et al.'s HELM or Zhuang et al.'s evaluation framework, to sharpen the novelty claim.

**Claim–Citation Audit**

| Claim | Strength | Evidence |
|---|---|---|
| ICL predominantly leverages pretrained knowledge rather than learning new mappings | Strong | Directly supported by Pan et al. (2023) [21] |
| Larger models show qualitatively different ICL behavior | Strong | Directly supported by Wei et al. (2023) [31] |
| LLMs struggle with long-context information use | Strong | Directly supported by Liu et al. (2023) [8] |
| ICL lags behind supervised models on IE tasks | Strong | Supported by Han et al. (2023) [16], Li et al. (2023) [24], Gao et al. (2023) [32] |
| Existing alignment is insufficient for specification-heavy tasks | Moderate — inferential | Supported indirectly by Liang et al. (2023) [14] and Kaddour et al. (2023) [7] noting remaining gaps; direct evidence comes from the paper's own experiments |
| Dedicated instruction tuning yields substantial improvements | Moderate — from paper's own results | Not externally cited; relies on paper's experimental findings `[needs verification: specific improvement numbers]` |

<details><summary>Ground Truth (original Related Work)</summary>

```text
RELATED WORK
Limitations of In-context Learning and LLMs
One of the main limitations of in-context learn-
ing is its oversensitivity to many factors of prompt, including demonstration format (Mishra et al.,
2022a), demonstration permutation (Lu et al., 2022; Zhao et al., 2021), and label word (Zhao et al.,
2021), which poses a challenge for the application of ICL as poor prompts might even cause ICL
falls into random guessing (Dong et al., 2022; Weng, 2023). Although ICL has become the default
method for using LLMs, its specific working conditions are still unclear. Many studies find that
in-context learning can still perform well even when using “unreasonable prompts” (Kaddour et al.,
2023), such as irrelevant prompt (Webson & Pavlick, 2022), flipped or random labels (Min et al.,
2022; Wei et al., 2023; Pan et al., 2023). These limitations may pose potential risks to the application
of ICL (Ganguli et al., 2022; Perez et al., 2022).
In the era of LLMs, particularly since the introduction of ChatGPT (OpenAI, 2022), many works
have focused on examining the limitations of LLMs’ capabilities. Numerous studies have iden-
tified the limitations of LLMs in addressing certain natural language tasks, such as mathematical
reasoning (Hendrycks et al., 2021; Bang et al., 2023; Frieder et al., 2023; Zhuang et al., 2023),
logical reasoning (Liu et al., 2023a; Qin et al., 2023; Xu et al., 2023a; Bang et al., 2023), world
knowledge recalling (Yu et al., 2023a; Sun et al., 2023a; Mallen et al., 2023), and information ex-
traction (Jimenez Gutierrez et al., 2022; Li et al., 2023a; Han et al., 2023; Gao et al., 2023a). These
works typically evaluate LLMs using in-context learning and often attribute failures to the limita-
tions of LLMs themselves, overlooking the potential limitations of in-context learning. For example,
Li et al. (2023a); Han et al. (2023) observe that LLMs underperform in information extraction (IE)
tasks, which are mostly covered by specification-heavy tasks, and conclude that LLMs are incapable
of effectively tackling IE tasks. However, through the decoupling analysis of LLMs and in-context
learning, we find that it is the in-context learning, not the LLMs, that causes the poor performance.
In the paper, we identify the limitations of ICL in handling specification-heavy tasks and demonstrate
that the neglect of alignment causes the limitations of ICL. We call for more research on uncovering
the limitations of ICL for a more helpful, safe, and trustworthy application of LLM+ICL paradigm.
LLM Alignment
The general goal of alignment is to align AI models with human expecta-
tions (Kenton et al., 2021; Wang et al., 2023; OpenAI, 2023b), which is also the focus of alignment
in the paper. The rise of LLMs raises broad safety and ethics concerns, rendering that recent align-
ment studies mainly focus on alignment with human values (Leike et al., 2018; Ray et al., 2019;
Hendrycks et al., 2020; Gabriel, 2020; Tamkin et al., 2021; Bai et al., 2022a). The mainstream
alignment methods can be primarily categorized into two types: reinforcement learning from hu-
man feedback (RLHF) (Ouyang et al., 2022; Bai et al., 2022b; Dong et al., 2023) and instruction
tuning (Wei et al., 2021; Chung et al., 2022; Iyer et al., 2022; Wang et al., 2022c; Sun et al., 2023b;
Zhou et al., 2023a; Li et al., 2023c). In the paper, we preliminarily utilize the instruction tuning
method to align LLMs with humans on specification-heavy tasks. The performance of in-context
learning is significantly improved after alignment, but still well below that of SoTA. We advocate
for further research on developing more advanced alignment methods for specification-heavy tasks.
```
</details>
