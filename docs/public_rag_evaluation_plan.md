# 公开数据 RAG 评测方案 v1

本方案在运行模型前固定。目的：用公开人工标注检查检索能力，并通过配对实验定位召回损失。不是官方排行榜提交，也不替代完整多 Agent、PDF 解析和前端的验收。

## 数据与隔离

- **BEIR SciFact**：完整 5,183 篇论文摘要，官方 test 的全部 300 个查询及 qrels；从官方 train 按 `sha256("tech-scout-public-v1:" + query_id)` 排序取 40 个查询，只用于选择 RRF 权重。全文问答不在这个数据集上运行。
- **AI2 QASPER v0.3**：从官方 test 确定性抽取 100 个问题：50 个抽取式、15 个自由回答、15 个是非、20 个无答案问题，每篇论文最多 2 题。所有标注对“是否有答案”必须一致；有答案题必须至少有一份标注的全部证据能匹配正文段落。只使用这些完整匹配标注，记录筛选统计与原始题号。不以模型表现筛题。
- QASPER 的检索单位是正文段落；特别长的段落按 700 token、80 token 重叠切开，评分时归并到原段落。按照原始任务限制在指定论文内检索。与跨论文的 SciFact 检索分开报告。
- 下载文件保留 SHA-256、来源和许可。只写入 `tech_scout_public_*` 独立集合，不覆盖日常知识库或上一轮评测。
- 原始下载、缓存、逐题日志保存于 `data/eval/public-rag-v1/`；方案、汇总、评测实现纳入版本管理。记录模型、维度、代码指纹、切分与分词方法。

## 配对检索实验

同一问题、同一语料、同一向量模型：

1. BM25：英文小写字母/数字正则分词，`rank-bm25==0.2.2` 默认参数，不使用标签扩写文档。
2. Dense：项目当前 `text-embedding-v4` 与 Milvus COSINE。
3. Dense20 + rerank：与生产配置一致的候选预算，当前 `qwen3.7-text-rerank` 排序。
4. Hybrid20 + rerank：BM25 top100 与 Dense top100 做 RRF，融合后取 20，再用同一重排器。
5. Hybrid50 + rerank：融合后取 50，检查增加候选预算的独立影响。

RRF 常数固定 60，Dense 权重固定 1，BM25 权重只在 SciFact train40 上从 0.5、1、2 中选择。以候选 Recall@20 优先、nDCG@10 次优先，最终再按权重小者打破平局；随后冻结，不再根据 test 调参。QASPER 复用这个权重。

Milvus 检索结果另与归一化向量的 NumPy 精确余弦 top100 对照，避免把 ANN 索引损失误归因于模型。不得拿 test 标签选择检索结果。

## 指标和失败处理

- SciFact：宏平均 Recall@1/3/5/10/20/50、MRR@10、nDCG@10。候选 Recall@20/50 与最终 Recall@3/5 分开。Recall 分母为该问题全部相关文档，不是“至少命中一篇”的 Hit Rate。
- QASPER：有答案题的段落级 Recall，分母为有效人工标注证据段落的并集；另报最大单标注覆盖率，避免把标注者选择差异藏在一个数字里。20 个无答案题不进入 Recall 分母。
- 对 SciFact 逐题配对差值做固定随机种子 20261217、2,000 次 bootstrap，报告 95% 区间。它只反映此测试集抽样不确定性，不证明跨领域泛化。
- 记录各阶段耗时、API 调用与 token 用量、错误和重排降级；API 失败保留候选原序并标记，不删除失败题。重排失败率单列。
- QASPER 的 100 题进一步运行实际 `quick_report → Researcher → tools → RAG`，关闭联网，工具调用预算沿用项目。适配器只增加论文范围过滤和固定评测索引；不改提示词、不向模型提供 gold。
- 自动统计运行成功率、无答案识别、实际查询数、工具/模型用量、引用 ID 合法性与实际检索证据覆盖。引用合法不代表语义正确；`completed` 也不是答案准确率。
- 按每类问题题号哈希排序各取 5 题，共 20 题做答案语义审阅，保留依据与错误类型。审阅由本次实现助手完成，不宣称独立人工专家评测或官方 QASPER Answer F1。不因答案长或语言不同使用失真的 token F1。

## 可复现与范围

Embedding 缓存绑定输入文本与模型/服务地址；运行缓存绑定代码及配置。保留每次调用的原始结果，断点续跑复用已成功阶段，不把重试当第一次延迟。实验改进先在评测适配器中验证，未经集成不称生产已有功能。

来源：[BEIR](https://github.com/beir-cellar/beir)、[SciFact 原论文](https://aclanthology.org/2020.emnlp-main.609/)、[SciFact 许可](https://github.com/allenai/scifact/blob/master/LICENSE.md)、[QASPER 原论文](https://aclanthology.org/2021.naacl-main.365/)、[AI2 数据页](https://allenai.org/data/qasper)。SciFact 的 claims/annotations 为 CC BY 4.0，摘要来源 S2ORC 使用 ODC-By 1.0；QASPER 数据为 CC BY 4.0。
