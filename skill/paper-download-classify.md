# Paper Download & Classify

把已筛选论文下载到项目工作区，并按有机研究分类整理。这个流程只处理“落盘与整理”，不重新做文献检索。

## Workflow

### Step 1 — 确认输入论文表

输入必须至少包含：

- 标题
- 可验证论文链接
- 年份
- 分类线索或相关性说明

如果没有论文表，先跑 `SKILL.md` 里的 Academic Search workflow。

### Step 2 — 确定输出位置

不要把运行产物写进 skill 所在目录。默认写到项目根目录：

```text
research/<topic-slug>/
├── papers/
└── drafts/
```

如果用户指定了输出目录，以用户指定目录为准。

### Step 3 — 判断本地分类目录

根据论文集合自行判断需要哪些分类文件夹。分类应服务后续阅读和写作，不要机械照搬会议、年份或机构。

分类原则：

- 目录代表研究类别，不代表单篇论文。
- 禁止“一篇论文一个文件夹”。
- 目录数应明显少于论文数；小样本时宁可少分。
- 文件夹名短且稳定，建议 1-3 个英文词：`benchmarks`、`methods`、`training-free`、`planning`。
- 优先考虑有机分类轴：工作性质（method / benchmark / survey）、方法类别（training-based / training-free / prompting-only）、任务场景（math / planning / code / web）。
- 若某篇论文跨类，只放入主类别目录，副类别写入 metadata。

默认目录形态：

```text
research/<topic-slug>/papers/
├── metadata.md
├── benchmarks/
│   ├── YYYY-short-title-a.pdf
│   └── YYYY-short-title-b.pdf
├── methods/
│   └── YYYY-short-title-c.pdf
└── surveys/
    └── YYYY-short-title-d.pdf
```

跨类论文只放在主类别目录，副类别写进 `metadata.md`，不要复制多份 PDF。

### Step 4 — 下载 PDF

- 优先下载官方 PDF：OpenReview / arxiv / proceedings
- 下载前实际 fetch 验证链接可达，且页面内容匹配论文标题
- 文件名格式：`YYYY-short-title.pdf`
- `short-title` 用英文小写、连字符和数字；避免中文、空格、全角符号和 Unicode replacement character
- 下载失败时保留 metadata 记录，并写明失败原因

### Step 5 — 写 metadata

在 `research/<topic-slug>/papers/metadata.md` 中记录：

| 字段 | 含义 |
|---|---|
| title | 论文标题 |
| year | 发表年份 |
| primary_category | 主分类目录 |
| secondary_categories | 副分类，没有则留空 |
| local_path | 本地 PDF 路径；下载失败则写 `missing` |
| source_url | 已验证来源链接 |
| role | 这篇论文在研究脉络中的一句话定位 |
| download_status | `downloaded` / `failed` / `skipped` |

## IRON Rules

- 不要下载未验证链接。
- 不要把 PDF、metadata 或 draft 写进 skill 目录。
- 不要为跨类论文复制多份 PDF。
- 不要创建空分类目录。
- 不要创建“一篇论文一个文件夹”的分类结构。
- 不要用乱码、中文或不可移植字符命名 PDF。
- 分类不确定时，先按“后续写 Related Work 是否好用”来决定。
