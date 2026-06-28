# KEG Related Work — gold originals (writing benchmark)

Real Related Work sections from two representative KEG papers (Tsinghua Knowledge Engineering Group / Jie Tang),
used as the gold target + style baseline for the AI-generated drafts.

---

## 1. AgentBench (ICLR 2024) — benchmark paper, 3 paragraphs

Source: ICLR 2024 proceedings PDF (fetched & verified).

> **Evaluation of LLMs.** The general capabilities of self-supervised (Liu et al., 2021) LLMs
> (Brown et al., 2020; Chowdhery et al., 2022; Zhang et al., 2022; Scao et al., 2022; Zeng et al.,
> 2022; Touvron et al., 2023), especially those chat-aligned ones (Ouyang et al., 2022; Anthropic,
> 2023a; OpenAI, 2023), have refreshed people's impression on deep learning systems and
> significantly transcended the conventional scope of NLP evaluation. It thus makes the evaluation
> of LLMs an urgent and challenging problem. Compared to previous efforts focusing on a subset
> of specified tasks (Wang et al., 2019; Wang et al.; Gehrmann et al., 2021), an increasing number
> of benchmarks are including broader spectra of tasks and datasets (Hendrycks et al., 2021b;
> Liang et al., 2022; Srivastava et al., 2023) in the evaluation. However, most of them are still
> limited to traditional tasks and thus fail to evaluate LLMs' open-ended generation, multi-round
> interaction, and ability to act as agents.
>
> **LLM-as-Agent.** In pre-LLM era, text game environments such as TextWorld (Côté et al.,
> 2019), Jericho (Hausknecht et al., 2020), and LIGHT (Urbanek et al., 2019) are dominant in
> language agent study which bases on BERT (Devlin et al., 2019) and reinforcement learning.
> With the advent of LLMs, the study of LLM agents begins to thrive (Huang et al., 2022),
> especially after Chain-of-Thought (Wei et al., 2022b) came out. ReAct (Yao et al., 2023b) is a
> pioneer work to combine CoT reasoning and actions in agent tasks. Later, a multitude of advanced
> reasoning strategies (Kim et al., 2023; Shinn et al., 2023; Wang et al., 2023d; Liu et al., 2023;
> Yao et al., 2023a; Gu et al., 2023) and applications including frameworks (Richards, 2023;
> Nakajima, 2023; age, 2023) and multi-agents (Park et al., 2023; Hong et al., 2023; Wu et al.,
> 2023) for LLM-as-Agent have emerged and arouse much public interest. Nevertheless, limited
> datasets and models and available on the topic, without a standard and comprehensive benchmark.
> AGENTBENCH presents the first systematic benchmark for evaluating LLM-as-Agent with a broad
> coverage of tasks and available LLMs. Additionally, it also initiates the idea of adopting agent
> tasks to measure LLM performance.
>
> **Evaluating LLMs in Executive Environments.** As LLMs become increasingly capable of
> real-world challenges, there is also a trend to evaluate them in executive environments rather
> than static datasets. Besides text games (e.g., ALFWorld (Shridhar et al., 2020b)), another main
> stream of works lies in code execution. APPS (Hendrycks et al., 2021a), HumanEval (Chen et al.,
> 2021) and MBPP (Austin et al., 2021) pioneer the effort to evaluate code LLMs for functional
> correctness instead of text similarity. The paradigm has been later widely recognized and adopted
> in following works (Li et al., 2022b; Zheng et al., 2023; Nijkamp et al., 2023). However, few
> previous code evaluation frameworks consider multi-round interactions. A concurrent work
> InterCode (Yang et al., 2023) releases a framework that allows evaluation of interaction between
> models and Bash and SQL environments, which are similar to OS and DB tasks in AGENTBENCH.

**Structure breakdown**: 3 paragraphs; each **led by a bold topic phrase**; high-density grouped
citations (5–8 cites in one sentence); each paragraph turns with "However / Nevertheless" then a
one-sentence positioning of this paper ("AGENTBENCH presents the first…"). No writing scaffolding,
no per-paper enumeration, no "we are the first to ever" fluff.

---

## 2. WebGLM (KDD 2023) — method paper, 4 paragraphs + lead sentence

Source: arXiv HTML v1 (fetched & verified).

> The construction of web-enhanced QA systems is a systematic project that requires cross-domain
> collaboration, including large language models, open-domain question answering, retrieval
> augmentation, and reinforcement learning from human feedback. Here we briefly introduce
> related literature on them.
>
> **Large Language Models (LLMs).** … Typical LLMs include GPT-3 (Brown et al., 2020),
> PALM (Chowdhery et al., 2022), OPT (Zhang et al., 2022), BLOOM (Scao et al., 2022), and
> GLM-130B (Zeng et al., 2022). One of the fascinating LLM properties is prompt-based
> in-context learning (ICL) … Recent works have been focusing on the optimization (Liu et al.,
> 2022; Su et al., 2022; Min et al., 2022a; Zhao et al., 2021) and analysis (Min et al., 2022b; Xie
> et al., 2021; Rubin et al., 2022) of ICL.
>
> **Open-domain Question Answering (Open QA).** Traditional QA datasets such as SQuAD
> (Rajpurkar et al., 2016) assume the reference is available. On the contrary, open-domain QA
> targets the open world … Recent attempts include ELI5 (Fan et al., 2019) … and WebGPT
> (Nakano et al., 2021) … WebGLM aims to provide another effective and cost-effective solution
> for the challenge.
>
> **Retrieval-augmentation.** Mainstream information retrieval approaches include sparse-vector-
> based BM25 and TF-IDF, and the recent dense-vector-based methods such as DPR (Karpukhin et
> al., 2020) and Contriever (Izacard et al., 2022a). The idea of retrieval-augmented language
> models introduced by REALM (Guu et al., 2020) … Following representative works include RAG
> (Lewis et al., 2020), Fusion-in-Decoder (Izacard and Grave, 2021), and Atlas (Izacard et al.,
> 2022b). … In this work, WebGLM tackles the problem efficiently by distilling LLMs' knowledge
> to smaller retrievers.
>
> **Reinforcement Learning from Human Feedback (RLHF).** … BLEU (Papineni et al., 2002)
> and ROUGE (Lin, 2004) … Other methods, such as BERTScore (Zhang et al., 2019) … some work
> advocates learning scorers from human feedback (Stiennon et al., 2020; Ouyang et al., 2022) …
> Such methods, which WebGPT is also affiliated with, have achieved great success.

**Structure breakdown**: a one-sentence **overview lead** names the 4 subfields this paper spans →
4 bold topic paragraphs, one subfield each; dense grouped citations; key paragraphs (Retrieval /
Open QA) end with a one-sentence "In this work, WebGLM…" positioning; background paragraphs
(RLHF / LLM background) only sketch the lineage, no forced bridge back to this paper.

---

## KEG RW style checklist (turned into actionable writing rules)

| # | Rule | Does the AI do it? |
|---|---|---|
| K1 | ≤ 3–4 paragraphs; benchmark paper 3, method paper 4 | Partial (tends long) |
| K2 | Each paragraph **led by a bold noun phrase** ("LLM-as-Agent.") | Weak (has headings but verbose) |
| K3 | High-density grouped citations: 5–8 cites per sentence, no enumeration | No (too sparse, enumerates) |
| K4 | Paragraph-ending positioning of this paper, with However/Nevertheless turn | Yes |
| K5 | Optional one-sentence "overview lead" naming the subfields (method papers) | No |
| K6 | Background paragraphs do NOT force a bridge back to this paper | No (every paragraph hard-bridges, redundant) |
| K7 | Zero writing scaffolding, zero empty novelty claims | Yes |
| K8 | All citations real; IDs/venues accurate | Caveat (depends on search hits; IDs not verified one by one) |
