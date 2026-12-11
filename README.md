# Policy-Comparison（V2）

外规内化：把外部制度与内部制度编译到**同一套类型化语义空间**，再用**确定性
求解器**核验每一条外规义务是否被内规承接，并以**可复核的反例**给出差异。

> 本仓库当前处于 **V2.1 重建期**：V1 的实现与文档已归档到
> [`Archive/v1/`](Archive/v1)（归档说明见
> [`Archive/v1/MIGRATION.md`](Archive/v1/MIGRATION.md)）。V1 的 M0–M5、E1–E7
> 与 Issue #1–#7 已由用户结束（superseded / not planned），**不表示旧验收达标**。

## V2 的问题定义

对每一条外规原子义务回答：**内规体系是否承接了它，若未承接，具体差在哪里、
在什么情形下差？**

与 V1 的区别是本质的：

| | V1（已归档） | V2（当前） |
|---|---|---|
| 入口 | 条款召回 + LLM 初审 + Agent 复核 | 语义编译 + 确定性求解 + 统一优化 |
| 输出 | 差异描述（可比性差） | 模型反例、蕴含证明、未知项、未决语义 |
| 角色 | 单一模型 | role A（GLM）与 role B（DeepSeek）**独立**形式化，互不可见 |
| 判据 | 模型判断 | Z3 求解：SAT 是模型中的候选缺口，UNSAT 是给定模型下的蕴含 |
| 业务结论 | 隐含在文本里 | **不由本仓库判定**：结果全部 `pending`，由外部验收者裁定 |

## 执行合同

- 架构与数学边界：[Doc/V2-Architecture.md](Doc/V2-Architecture.md)
- 总任务：[#8](https://github.com/sgly2004/Policy-Comparison/issues/8)
- 四模块：[#9](https://github.com/sgly2004/Policy-Comparison/issues/9) /
  [#10](https://github.com/sgly2004/Policy-Comparison/issues/10) /
  [#11](https://github.com/sgly2004/Policy-Comparison/issues/11) /
  [#12](https://github.com/sgly2004/Policy-Comparison/issues/12)
- 工程执行规范：[AGENTS.md](AGENTS.md)

## 模块与阶段顺序

```
freeze → formalize A → canonicalize (K0) → formalize B (registry hint)
      → verify equivalence (F0) → fidelity loop (Kf)
      → verify equivalence final (Ff) → verify compliance (C0 on Kf)
      → business loop (Kfinal) → verify compliance final (Cfinal) → report
```

阶段顺序是合同，不是实现细节：**忠实性优化先于首次合规检查**（V2-G08），
role B 必须携带 `hint=registry K0` 且看不到 role A 的规则。合规查询只断言
激活条件，**绝不把待证明的外规要求当作假设**；许可、禁止、构成性规则各有
独立语义。

| 模块 | 职责 | 目录 |
|---|---|---|
| M1 | 语义形式化（Concepts + Rules 一次联合输出） | `src/policy_comparison/formalize/` |
| M2 | 候选召回、关系判断、安全归一（K0） | `src/policy_comparison/canonicalize/` |
| M3 | Z3 编码、等价核验、合规核验 | `src/policy_comparison/verify/` |
| M4 | 证据检索、诊断、补丁事务、敏感性分析 | `src/policy_comparison/optimize/` |

共享契约在 `src/policy_comparison/core/`：`LocalBundle`（M1 输出）、
`KnowledgeSnapshot`（M2/M4 输入输出）、`CheckResult`（M3 输出）、
`DiagnosticIssue`/`Patch`（M3 输出、M4 输入）。所有记录带版本与内容 hash，
一个运行能证明它消费的正是上一阶段的输出。

## 安装与运行

Python 3.11+。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e ".[dev]"
```

模型路径读取环境变量 `PIPELINE_GLM_PRO_API_KEY` 与
`PIPELINE_DEEPSEEK_API_KEY`（写在本地 `.env`，已 git-ignore）；
确定性路径（导入、校验、求解、测试）不需要密钥，也不需要网络。

```bash
# 语料清单
PYTHONPATH=src .venv/bin/python -m policy_comparison.cli inventory

# 冻结域（文档、条目 id、内容 hash、每份文档的纳入/排除理由）
PYTHONPATH=src .venv/bin/python -m policy_comparison.cli freeze \
  --config configs/v2-procurement.yaml --out artifacts/local/frozen-procurement.json

# 正式运行（一个不可变 run 目录）
PYTHONPATH=src .venv/bin/python -m policy_comparison.cli run \
  --config configs/v2-procurement.yaml

# 续跑（严格匹配身份：输入、配置、模型、prompt、schema、encoder、split）
PYTHONPATH=src .venv/bin/python -m policy_comparison.cli resume \
  --run-dir artifacts/local/runs/<run_id>

# 从原始产物重算完整性
PYTHONPATH=src .venv/bin/python -m policy_comparison.cli verify-run \
  --run-dir artifacts/local/runs/<run_id>
```

配置：

- `configs/v2-procurement.yaml`：正式冻结域（采购与供应商管理，15 份文档）。
- `configs/v2-preflight-dev.yaml`：开发预检域（冻结域之外的 6 份文档、18 条
  显式条目，每条带理由）。预检是开发检查，不是业务结论。

## 证据与运行约定

- 每次实验一个**不可变 run_id**、一个独占目录；run 内**只有一个 writer**，
  租约被接管后的旧进程写盘会被拒绝。
- 每个真实请求/响应、每条 Item、每个查询、每个补丁即时落盘；产物**不覆盖**，
  重跑写新版本并记录 supersede 事件。
- 阶段级 fingerprint 决定「可复用」；commit 与 dirty diff 只作**溯源**，
  不阻断续跑。
- 失败、unknown、unsupported、真实差异与未决**全部保留**，不做过滤。
- 业务标签只用于**输出冻结之后**的候选对照表，对应关系一律 `pending`。

## 测试

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

`tests/unit`（契约与确定性组件）、`tests/integration`（真实 Z3 后端、
真实归一化、真实补丁事务）、`tests/regression`（业务语义回归：同名异义、
角色交换、only-if 方向、AND/OR、否定、多义务、数值单位、时间与例外、
阈值单向包含、关系链矛盾、B 不污染 A、双向等价、非适用、背景矛盾、空真防护）。
测试不需要密钥与网络。

## 数据边界

本仓库是公开仓库。真实制度原文、历史复核表、组织事实、原始模型请求与
凭据**只保留在授权本地环境**（`data/`、`artifacts/local/`，均已
git-ignore）。公开仓库只提交脱敏摘要与 hash。原始制度与模型请求不公开上传；
审查包由用户本人在本地导出后交给外部验收者。

