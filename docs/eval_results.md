# 三种检索模式评测结果

日期：2027-01-02  
评测集：`data/eval_set.csv`（10 条问题，每条 1 个 gold 关键词）  
评测脚本：`src/eval.py --mode <vector|bm25|hybrid>`  
判定方式：gold 关键词出现在 Top-5 任一结果的「文件路径 + 小节路径 + 片段正文」中即记为命中。

## 1. 总体结果

| 检索模式 | 命中数 | Recall@5 | 相对向量基线 |
|---|---|---|---|
| vector（仅向量余弦） | 9 / 10 | 90.0% | 基线 |
| bm25（仅关键词 BM25） | 10 / 10 | 100.0% | +10 个百分点 |
| hybrid（向量 + BM25，RRF 融合） | 10 / 10 | 100.0% | +10 个百分点 |

说明：评测集只有 10 条，1 条即 10 个百分点，上述差异只能说明在该小样本上的表现，不能作为统计显著的结论；D6 会扩充到 20 条后重跑。

## 2. 逐题命中情况

| 序号 | 问题 | vector | bm25 | hybrid |
|---|---|---|---|---|
| 01 | How do I declare a path parameter with a type? | 命中 | 命中 | 命中 |
| 02 | How do I read query parameters with default values? | 命中 | 命中 | 命中 |
| 03 | How do I create a dependency? | 命中 | 命中 | 命中 |
| 04 | How do I add CORS middleware to the app? | 命中 | 命中 | 命中 |
| 05 | How do I upload a file? | 命中 | 命中 | 命中 |
| 06 | How do I use background tasks? | 命中 | 命中 | 命中 |
| 07 | How do I read HTTP headers in a path operation? | **未命中** | 命中 | 命中 |
| 08 | How do I create an API router? | 命中 | 命中 | 命中 |
| 09 | How do I return a response model? | 命中 | 命中 | 命中 |
| 10 | How do I serve static files? | 命中 | 命中 | 命中 |

## 3. 差异分析

### 3.1 唯一的分歧：Q7

Q7 的 gold 关键词是 `Header`。

- **vector**：Top-5 被 `tutorial/first-steps.md` 等通用页面占满（相似度 0.647–0.713）。问题里的 "path operation" 是 FastAPI 对路由函数的称呼，向量检索被这个词拉向 "First Steps" 等讲 path operation 的页面，没能在前 5 条里带出标题或正文含 Header 的片段，因此未命中。
- **bm25**：Top-5 中出现两条含 `Header` 的片段（`advanced/behind-a-proxy.md` 的 "Proxy Forwarded Headers" 小节、`tutorial/testing.md` 的测试示例），Q7 判定为命中；但 Top-1 仍是 `how-to/general.md`（"path operation" 关键词匹配到 Deprecate a Path Operation）。也就是说，BM25 补上了关键词召回，但对 "path operation" 这类高频短语同样没有理解能力。
- **hybrid**：RRF 融合后，Q7 的 Top-5 同时保留了向量路的第一名 `tutorial/first-steps.md`，又引入了 BM25 路的 `advanced/response-headers.md`（第 3 名）和 `advanced/behind-a-proxy.md`（第 5 名），从而覆盖了 gold 关键词。两路互补的效果在 Q7 上最明显。

### 3.2 Top-1 的变化

部分题目两路的 Top-1 不同，融合后由 RRF 综合决定。例如：

| 题号 | vector Top-1 | bm25 Top-1 | hybrid Top-1 |
|---|---|---|---|
| 01 | `tutorial/path-params.md` | `tutorial/body-fields.md` | `tutorial/path-params-numeric-validations.md` |
| 03 | `tutorial/sql-databases.md` | `deployment/server-workers.md` | `tutorial/dependencies/sub-dependencies.md` |
| 05 | `tutorial/request-files.md` | `tutorial/request-files.md` | `reference/uploadfile.md` |
| 07 | `tutorial/first-steps.md` | `how-to/general.md` | `tutorial/first-steps.md` |
| 09 | `tutorial/response-model.md` | `how-to/general.md` | `tutorial/response-model.md` |

可以看到：BM25 的 Top-1 有时会被高频词带偏（如 Q03 的 "dependency" 命中了讲 server workers 的页面），而 hybrid 在保留两路召回的同时，通常会回到与问题主题更贴近的页面；但由于评测判定只看 gold 关键词是否落在 Top-5 内，Top-1 的变化不直接反映在 Recall@5 上。

### 3.3 指标口径的局限

当前 gold 是单个关键词，且判定用子串匹配，口径偏宽：

- Q7 的 `Header` 在 `behind-a-proxy.md`、`response-headers.md`、`testing.md` 等多个页面都会出现，命中不等于真正定位到 `tutorial/header-params.md`；
- 因此 bm25 / hybrid 的 100% 应理解为「在这套 10 题、单关键词判定下没有漏掉」，不代表问答效果已经完美；
- 后续改进方向：扩充评测集（D6 到 20 条）、为每题标注更具体的 gold（更长的短语或指定 gold 文件路径）、人工检查引用准确率。

## 4. 复现命令

```bash
python src/eval.py --mode vector
python src/eval.py --mode bm25
python src/eval.py --mode hybrid
```

融合参数位于 `src/retrieve.py`：`RRF_K = 60`、`CANDIDATE_N = 20`（两路各取前 20 个候选，再按 `1 / (60 + rank)` 求和取前 5）。
