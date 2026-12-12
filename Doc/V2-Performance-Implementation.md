# PERF-01–07 实施与验收回执

执行依据为 [#14 的实施评论](https://github.com/sgly2004/Policy-Comparison/issues/14#issuecomment-7644068926)。代码在 `codex/v2-performance-assessment`。正式作业 `v2-procurement-20261212T024211-1b951098` 的来源提交是 `a5ddf46`。本轮仅从该作业读取状态。冻结域清单为 `481412a7abd9ca8e30228eb0e62505e71905d38c89507c86f3f0ad99871bd4f2`，1,878 条中 745 条内规、1,133 条外规。

## 实现和版本边界

- `encoder.backend: global` 默认在 Pipeline 进程内加载本地 Qwen3，分名称与定义做精确余弦 TopK、BM25 与既有融合。按照类型相容性筛选候选，保留兼容的同名边与未决。旧 `legacy_bge` 可继续使用原 HTTP 检索与重排。新路径的 B 对齐只发出 B 查询，文档池为 A 的规范概念，B 文档不再竞争排名。A/B 保持各自的原始规则。
- 向量按模型文件字节、Tokenizer、库版本、模式/指令、批次配置和实际文本寻址。Qwen3 在进程中常驻，未命中才前向。名称和定义可以复用相同的实际模型输入，非空查询前缀会区别查询和文档。向量写入使用原子替换，固定检索语料的 BM25 倒排索引和候选按内容保存。
- 判别仍经过原 RelationJudge、证据门、Reconciler 与 Z3。全局候选、完整判别请求、最终绑定分别识别。仅 Norm 编辑可保留概念对齐；ID 相同但定义、范围、参数、证据、背景变化会重新验证。试算保留内容寻址证据，正式对齐索引只由正式阶段发布。
- 颁布固定公式的已重放 SAT/UNSAT 可在同一求解器中复用，身份包括完整上下文、目标、观测项、名称和后端条件。超时、未知和错误不进入缓存。目标级敏感性继续使用全域约束，沿用现有试算预算。记录实际求解和复用事件。涉及共享背景的结果重新核验范围仍保守。
- 方法参考 [KGGen §4.3](https://arxiv.org/html/2502.09956v2) 与 [KGGen 去重源码](https://github.com/stair-lab/kg-gen/blob/6259b4c71523ceae75dafb4acec2eb833bef8f8e/src/kg_gen/utils/llm_deduplicate.py) 的向量、BM25 与模型消歧，[EDC 源码](https://github.com/clear-nus/edc/blob/02aad17e2fc1e9845c84746b384e7fd3160edc1a/edc/schema_canonicalization.py) 的定义召回与后续判别，以及 [AWS ARc §3.1.1](https://arxiv.org/html/2511.09008) 的描述向量、同名异义与引用重写。各方法的原论文和源码采用原许可证。本项目沿用自己的 BM25、融合、规则重写和等价核验实现。

## 候选和计时账本

固定输入取自既有 18 条预检 `v2-preflight-dev-20261211T232318-8e1ae8e4`。从既有服务缓存按 SHA-256 键读取了 253/253 个已有向量，向 GPU 主机发送的只有缓存键。原向量集合审计哈希 `348917c2ae0d7e4017d2231b0896be6b4ca2eae6b0619886d46a4846f829ca4a`。按原始批次重放 BGE 返回排序，K0 和首次 B 对齐均与历史判别边完全对账。本轮新增 LLM 请求、重放 LLM 请求、Qwen3 前向、BGE 前向各 0。使用了历史排序及向量，没有为新增候选生成语义标签。

| 阶段 | 旧边 | 新边 | 新增 / 移除 | 共同有向候选改序 | 旧实际接受的边仍召回 |
| --- | ---: | ---: | ---: | ---: | ---: |
| K0 | 431 | 1,495 | 1,068 / 4 | 573 | 4/4 合并边 |
| B 对齐 | 682 | 1,425 | 826 / 83 | 351 | 83/83 绑定候选 |

K0 移除的候选里有 2 条带引文的历史互斥提案。对齐移除的候选里有 32 条互斥、2 条包含、1 条等价提案。最后一条对应的 B 概念另有旧接受绑定，该绑定在新候选中保留。其余损失的语义影响仍待外部核查。旧 K0 没有经数学证明的包含或互斥约束。新增/移除候选通过规则引用最多可能影响 17/18 条；这是影响范围统计，未据此宣称实际核验结果发生变化。若需在完成候选审查前延续旧候选口径，显式使用 `legacy_bge` 对照。不能称新排序无损。

| 阶段 | 既有真实墙钟 | 新路径证据 |
| --- | ---: | --- |
| M1 A/B | 189 / 84 s（预检，含响应重放） | 模型策略和条款范围未变，新版本未调用。 |
| K0 检索 | 127 s（预检，4 批远端） | 约 0.056 s，本机历史向量热缓存，0 次语义 HTTP，0 次编码。 |
| 首次 B 对齐检索 | 146 s（预检，4 批远端） | 约 0.064 s，同一对照口径，0 次语义 HTTP。 |
| K0 与 B 判别 | 47 个既有新增批次 | 新候选若从冷缓存全判，按每批 24 对约 123 批。正式域判别耗时可能上升，实际调用量、Token 和延迟未知。 |
| 忠实性及 Ff | 249 / 144 s（预检，Ff 含约 143 s 重复检索） | 仅 Norm 变化时复用原对齐；实际模型与全域重检耗时未知。 |
| C0 / 业务循环 | 0.4 / 194 s（预检） | 相同已重放证明复用，仍包含全部背景与内规。全域节省未知。 |

本机热缓存计时只覆盖现有向量读取、BM25 索引和候选生成，未包含模型初始化、冷编码、网络和 LLM。旧全量 1,848 个串行语义 HTTP 批次和约 23.3 h 仍是旧路径估算，新路径这部分网络请求为 0；冷编码、矩阵搜索、候选持久化和增加的判别仍需实测，不能直接减去 23.3 h 作为总收益。候选及向量审计仅存授权本地。聚合账本 SHA-256 为 `43fd491625449705dd0b9bbb9efa09b781a530a5a1cba7c11402bee9985ec999`。

## GPU 部署条件和复现入口

只读探测发现 GPU 主机有 48 个可用逻辑 CPU、约 159 GiB 可用内存、约 2.0 TiB 可用磁盘，以及 RTX A6000 48 GB 的设备。已存在 Qwen3 权重和旧向量缓存。生产语义服务的 Python 3.10 环境含 Torch 2.6 和兼容 Qwen3 的 Transformers。独立 Python 3.11 环境可用，但检查到的 3.11 环境没有同时具备 z3-solver、锁定的 Pipeline 依赖和已验证支持 Qwen3 的 Torch/Transformers。两次探测都未加载模型。

部署需在授权的独立目录配齐 Python 3.11、`requirements.lock` 的版本、匹配 GPU 的 Torch 和支持该权重的 Transformers。项目 .env、制度原文、原始响应及样本需明确授权主机、目录和同步范围；本轮只处理现有缓存证据。实际启用前确认独立环境的企业模型网关可访问与模型磁盘读取权限。正式运行使用新 RunStore 目录，旧进程、旧服务、旧索引和结果继续保留。以下命令供获准启用后的独立版本使用：

```sh
# 仅在独立工作目录、授权数据同步并配齐依赖后执行。
export PYTHONPATH=src
export POLICY_QWEN_MODEL_PATH=/authorized/models/Qwen3-Embedding-4B
python -m policy_comparison.cli freeze --config configs/v2-procurement.yaml \
  --data-root /authorized/frozen-extractions --out /authorized/new-runs/freeze.json
# 核对冻结 manifest 和本记录中的 hash 后，再经授权启动真实模型执行。
python -m policy_comparison.cli run --config configs/v2-procurement.yaml \
  --data-root /authorized/frozen-extractions --manifest /authorized/new-runs/freeze.json \
  --run-root /authorized/new-runs
python -m policy_comparison.cli verify-run --run-dir /authorized/new-runs/NEW_RUN_ID
```

需要跨新 Run 复用向量时，可在新运行配置设置 `encoder.vector_cache` 为该授权主机的私有缓存目录。按实际模型字节分区。旧向量仅用于已记录的离线候选对账，没有导入新生产缓存。

## 验收

| ID | Engineering 状态 | 证据与剩余条件 |
| --- | --- | --- |
| PERF-01 | PASS | 现有 M2 入口的本地 Qwen3 + BM25、新旧显式配置、TopK 与原语义/数学判定。253 个真实向量的离线路径及本地回归。 |
| PERF-02 | BLOCKED | 新旧边和排序均已对账，旧接受边全部仍召回；37 条旧带引文提案缺失且 1,894 条新边外部语义尚未审查，保留旧对照。 |
| PERF-03 | BLOCKED | 同一 Pipeline 的服务器内路径与清单校验已接通，主机资源已实查。缺少确认的数据同步范围与兼容的独立依赖环境。未启动新服务器 Run。 |
| PERF-04 | PASS | 仅 B→规范库查询；同内容命中、同 ID 改范围失效、试算不发布正式对齐索引均有工程回归。 |
| PERF-05 | BLOCKED | 唯一文本、候选、判别批和求解事件可对账；同公式重放与约束/观测变更失效有实际 Z3 回归。新候选的判别工作量显著增加，完整正式耗时未测。 |
| PERF-06 | PASS | 新旧账本记录实测、估算及未知；明确热缓存召回与旧完整 HTTP 的计时边界。 |
| PERF-07 | PASS | 独立提交及本地回归，原正式 Run 在相同来源提交上继续记录阶段。业务质量仍待外部审查。 |

本项目没有新增外部索引服务、调度平台或第二条流水线。上述 PASS 为对应工程证据，任何业务等价性、准确率与覆盖率仍由外部审查。

回归命令为 `PYTHONPATH=src <local-python> -m pytest tests -o addopts='' -q --junitxml=<local-evidence>/regression-junit.xml`，270 通过、0 失败、0 跳过，exit 0。JUnit SHA-256 `f9faf598dd2c7bcbbe55cde1514c6a6651a0fc28e2a7eab637aee17a3cc3fccc`。对照脚本、历史向量、逐边变化、冻结清单与 JUnit 都保存在授权本地 `artifacts/local/perf14-audit.x1jjrh/`。
