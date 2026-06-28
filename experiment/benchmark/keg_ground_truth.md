# KEG 10 papers — Related Work Ground Truth

Extraction: PyMuPDF(fitz) | source: `KEG2024-2026/*.pdf` | data: `keg_cases.json`

| id | gold RW | paper |
|---|---|---|
| keg_01 | 2495 chars | AGENTIF- Benchmarking Instruction Following of Large La |
| keg_02 | 2582 chars | Agentic Reward Modeling- Integrating Human Preferences  |
| keg_03 | 2016 chars | Chaining the Evidence- Robust Reinforcement Learning fo |
| keg_04 | 1793 chars | DeepDive- Advancing Deep Search Agents with Knowledge G |
| keg_05 | no RW section | KOLA- CAREFULLY BENCHMARKING WORLD KNOWLEDGE OF LARGE L |
| keg_06 | 2615 chars | LongBench- A Bilingual, Multitask Benchmark for Long Co |
| keg_07 | 2122 chars | RM-BENCH- BENCHMARKING REWARD MODELS OF LANGUAGE MODELS |
| keg_08 | 4586 chars | SEAKR- Self-aware Knowledge Retrieval for Adaptive Retr |
| keg_09 | 2112 chars | Simulating Classroom Education with LLM-Empowered Agent |
| keg_10 | 3699 chars | WHEN DOES IN-CONTEXT LEARNING FALL SHORT AND WHY? A STU |

---

## keg_01 — AGENTIF- Benchmarking Instruction Following of Large Language Models in Agentic Scenarios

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

---

## keg_02 — Agentic Reward Modeling- Integrating Human Preferences with Verifiable Correctness Signals for Reliable Reward Systems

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

---

## keg_03 — Chaining the Evidence- Robust Reinforcement Learning for Deep Search Agents with Citation-Aware Rubric Rewards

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

---

## keg_04 — DeepDive- Advancing Deep Search Agents with Knowledge Graphs and Multi-Turn RL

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

---

## keg_05 — KOLA- CAREFULLY BENCHMARKING WORLD KNOWLEDGE OF LARGE LANGUAGE MODELS

> NOTE: this paper has no standalone Related Work section (prior-work discussion is folded into the Introduction). The excerpt below is the relevant part of the Introduction, for reference only:

```text
(no relevant excerpt located)
```

---

## keg_06 — LongBench- A Bilingual, Multitask Benchmark for Long Context Understanding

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

---

## keg_07 — RM-BENCH- BENCHMARKING REWARD MODELS OF LANGUAGE MODELS WITH SUBTLETY AND STYLE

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

---

## keg_08 — SEAKR- Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation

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
Zhang et al., 2024). Non-factual generation can
also be detected as uncertainty of LLMs by internal
state level consistency measuring among multiple
generations (Chen et al., 2023a).
These works potentially pave the way for im-
proving adaptive retrieval via examining the self-
awareness from internal states. Since model de-
coding breaks down continuous internal states into
discrete tokens, information loss during this pro-
cess is inevitable. Compared with output-level self-
awareness detection, internal states-level detection
is more substantial and therefore better suited for
adaptive retrieval.
```

---

## keg_09 — Simulating Classroom Education with LLM-Empowered Agents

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

---

## keg_10 — WHEN DOES IN-CONTEXT LEARNING FALL SHORT AND WHY? A STUDY ON Specification-Heavy TASKS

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
