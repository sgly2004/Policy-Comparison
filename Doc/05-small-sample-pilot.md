# 第二轮智网小范围验证

| 顺序 | Issue | 验证内容 |
| --- | --- | --- |
| 1 | [M0 #1](https://github.com/sgly2004/Policy-Comparison/issues/1) | 从既有条目读取内外规、文档版本、条目路径及来源锚点，冻结两侧样本。 |
| 2 | [M1 #2](https://github.com/sgly2004/Policy-Comparison/issues/2) | 用含逐字证据的概念提议验证共享概念表是否可用于编译。跨条目提议保留候选状态，后续用人工 gold 验证等价关系及增量维护。 |
| 3 | [M2 #3](https://github.com/sgly2004/Policy-Comparison/issues/3) | 用 M1 结果约束候选规范，验证引文、概念绑定及未决项，再用另一管网模型逐条审阅。随后实现统一有类型 AST 和人工 gold 行为测试。 |
| 并行 | [M4 #5](https://github.com/sgly2004/Policy-Comparison/issues/5) | 用人工 gold IR 检查空真、矛盾、阈值与反例重放，再对拍 Z3 与 Lean 的共享片段。 |
| 后续 | [M3 #4](https://github.com/sgly2004/Policy-Comparison/issues/4)、[M5 #6](https://github.com/sgly2004/Policy-Comparison/issues/6) | 先用 gold IR 验证切片与全量、增量与重建的一致性，随后集成并对照原 Pipeline。 |

真实条目由第二轮的 `解析与抽取结果` 直接加载。首次小测默认每侧两条，GLM 生成概念与候选规范，DeepSeek 独立审阅，三次请求串行。候选规范目前采用自然语言语义槽，审阅判定仅用于筛查。

在仓库根目录执行，运行环境需要 Python 3.11+ 和可通过系统信任链访问管网的 curl。凭据由本地环境文件加载，逐条结果存入本地受忽略的目录，终端输出聚合统计。

```sh
mkdir -p artifacts
PYTHONPATH=src python3 -m policy_comparison.pilot \
  --input 'data/第二轮-智网/解析与抽取结果' \
  --env-file .env --per-side 2 --local-output artifacts/small-sample.json
PYTHONPATH=src python3 -m pytest -q
```
