# 检索评测基线（2026-12-30）

本文件记录优化前的检索基线，作为后续 BM25 / RRF 混合检索（Issue #1）的对比基准。

## 运行方式

```bash
python src/eval.py
```

评测集：`data/eval_set.csv`，共 10 条英文问题，每条标注一个 gold 关键词。  
判定方式：gold 关键词出现在 Top-5 结果的「文件名 + 小节路径 + 片段正文」中即记为命中。

## 基线结果

| 序号 | 问题 | 结果 |
|---|---|---|
| 01 | How do I declare a path parameter with a type? | 命中 |
| 02 | How do I read query parameters with default values? | 命中 |
| 03 | How do I create a dependency? | 命中 |
| 04 | How do I add CORS middleware to the app? | 命中 |
| 05 | How do I upload a file? | 命中 |
| 06 | How do I use background tasks? | 命中 |
| 07 | How do I read HTTP headers in a path operation? | **未命中** |
| 08 | How do I create an API router? | 命中 |
| 09 | How do I return a response model? | 命中 |
| 10 | How do I serve static files? | 命中 |

**Recall@5 = 9 / 10 = 90.0%**

## 已知问题

- Q7 使用了 "path operation" 这一表述，检索结果被拉向 `first-steps.md` 等通用页面，未命中 `tutorial/header-params.md`。
- 当前仅有向量余弦检索一路，关键词匹配能力弱，对问法敏感。后续方向见 Issue #1（BM25 + RRF 混合检索）。
