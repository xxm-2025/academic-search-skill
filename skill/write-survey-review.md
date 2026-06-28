# Write Survey Review

这份文档只在用户要写长篇 literature review、survey、review paper 或需要判断 review 类型时使用。普通论文 Related Work 默认不读取这里，避免把短章节写成方法论说明。

核心目标：把“已有论文列表”组织成一个可复用的研究框架，而不是堆叠摘要。

## 什么时候使用

使用：

- 用户明确要写 survey / review paper / long literature review
- 用户要求系统整理一个领域、方法族、benchmark 版图或研究议程
- 用户关心 review 类型、检索边界、纳入排除标准、研究缺口分类

不使用：

- 普通 paper 的 1-3 页 Related Work
- 只需要基于已有论文写几段背景
- 只需要为 method section 找引用

## Step 1 — 判断 Review 类型

先判断用户真正需要哪种 review，不要默认 systematic review。

| 类型 | 适用场景 | 输出重点 |
|---|---|---|
| narrative literature review | 小规模背景综述，服务某篇论文或 proposal | 研究脉络、关键缺口、本文定位 |
| scoping / mapping review | 先摸清研究版图，主题宽、边界未完全确定 | 分类体系、研究分布、空白区域 |
| state-of-the-art review | 关注最新进展和未来方向 | 最新方法、趋势、开放问题 |
| semi-systematic review | 跨学科或概念不统一的宽主题 | 演化主线、主题聚类、research agenda |
| integrative review | 需要综合不同理论或方法，产出新框架 | taxonomy、conceptual model、theoretical framework |
| systematic review | 研究问题很具体，要求可复现筛选 | search strategy、inclusion/exclusion、quality appraisal |

如果没有系统搜索、质量评价和可复现筛选流程，不要把结果称为 systematic review。

## Step 2 — 设定 Review 边界

开始写作前先确定：

- research question：本次 review 回答什么问题？
- scope：覆盖哪些任务、方法、领域、时间范围？
- exclusion：哪些看似相关但不进入主线？
- evidence type：主要看理论、方法、benchmark、实验结果还是应用场景？
- output form：最终产物是 taxonomy、research agenda、conceptual model，还是普通叙事综述？

如果文献太多，优先收窄 research question，不要随手按年份或期刊机械截断。

## Step 3 — 建立 Synthesis Matrix

长篇 review 需要 synthesis matrix，不要只维护论文清单。

常用行/列字段：

| 字段 | 用途 |
|---|---|
| problem | 论文解决什么问题 |
| method_family | 属于哪类方法 |
| benchmark / data | 用什么数据或评测 |
| assumption | 依赖什么隐含假设 |
| finding | 主要发现是什么 |
| limitation | 留下什么限制 |
| gap_type | 理论 / 方法 / 评测 / 场景 / 数据缺口 |
| role_in_review | foundation / representative / contrast / frontier / outlier |

矩阵服务后续综合，不要求在最终正文完整展示。

## Step 4 — 组织章节结构

长篇 review 优先使用：

```text
Introduction
→ Thematic Sections
→ Synthesis / Taxonomy
→ Gaps and Future Agenda
→ Conclusion
```

每个 thematic section 内部可以轻量使用 CARS：

1. Territory：这组工作建立了什么共识或能力？
2. Niche：它们留下什么限制、争议或未覆盖空间？
3. Positioning：这组工作如何导向下一个问题、分类或研究议程？

不要强迫每段都写本文贡献。长篇 review 更重要的是每个 section 有自己的小结论。

## Step 5 — 写 Gaps 和 Research Agenda

不要写空泛的 “more research is needed”。默认从这些轴检查：

- theory：解释框架是否不足？
- construct：变量、概念或定义是否混乱？
- method：方法是否局限在某类假设或工具？
- benchmark / data：评测是否覆盖不足、泄漏、饱和或不可复现？
- context：场景、人群、语言、任务或部署条件是否单一？

好的 research agenda 应该能转成具体问题，例如：

```text
Existing work shows A under condition X, but it remains unclear whether A holds under condition Y.
Future work should test B using C, because current evidence cannot distinguish D from E.
```

## Output

默认输出：

1. review 类型判断和边界说明
2. synthesis matrix 摘要
3. thematic outline
4. review 正文草稿
5. gaps and future agenda
6. limitations of this review：说明哪些步骤没有做到 systematic 标准

## Rules

- 不要把小规模 related work 包装成 systematic review。
- 不要按论文、作者或年份机械排序；优先按主题、方法族、证据类型或缺口组织。
- 不要为了显得全面而扩大范围；范围越大，越需要明确边界。
- 综述的目标不是“讲全所有论文”，而是综合出一个可复用的理解框架。
