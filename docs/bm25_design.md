# BM25 关键词检索模块说明

对应 Issue：#1（方向 A：BM25 + RRF 混合检索）  
实现文件：`src/bm25.py`、`tests/test_bm25.py`

## 1. 为什么需要 BM25

原有检索只有向量余弦相似度一路：先把问题变成 1024 维向量，再与 1483 个片段逐一算余弦。它擅长语义近似，但对精确关键词不敏感，问法一变就可能跑偏（例如评测集 Q7）。  
BM25 是经典的关键词打分模型，按「词频 × 稀有度 × 长度归一化」给片段打分，两者互补，后续可融合（见 `retrieve.py` 的 hybrid 模式）。

## 2. 打分公式

对查询 $Q$ 和片段 $D$：

$$
\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot
\frac{tf(t, D) \cdot (k_1 + 1)}
{tf(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

其中：

- $tf(t, D)$：词 $t$ 在片段 $D$ 中出现的次数；
- $|D|$：片段词元总数，$\text{avgdl}$：全部片段的平均词元数；
- $\text{df}(t)$：包含词 $t$ 的片段数，$N$：片段总数；
- $\text{IDF}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$（加 1 保证非负，与 Lucene 的 BM25 一致）；
- 参数取 $k_1 = 1.5$、$b = 0.75$。

## 3. 分词规则

`tokenize(text)` 统一小写后，按以下规则切词：

| 输入 | 输出 |
|---|---|
| `Path Parameters` | `path`, `parameters` |
| `path_params` | `path`, `params` |
| `HTTPException` | `http`, `exception` |
| `FastAPI` | `fast`, `api` |
| `It's` | `it`, `s` |

- 先拆驼峰（`HTTPException` → `HTTP Exception`），再按下划线替换为空格；
- 最后用 `[a-z0-9]+` 提取字母数字词元，标点和空白都作为分隔符；
- 不做停用词过滤：`the`、`how` 等高频词会被 IDF 自动压低权重，保留更简单的实现。

索引文本 = 小节路径 + 空格 + 片段正文。小节路径里常含关键词（如 `Path Parameters > 声明类型`），一起索引能提高命中率。

## 4. 模块接口

| 名称 | 作用 |
|---|---|
| `tokenize(text)` | 文本 → 小写词元列表 |
| `BM25Index(documents, k1, b)` | 用片段字典列表构建内存索引；索引 `heading_path + text` |
| `BM25Index.from_texts(texts)` | 用纯文本列表快速建索引（测试/实验用） |
| `BM25Index.search(query, k)` | 返回 `[(score, document), ...]`，按得分降序，同分按原始顺序；只返回正分结果 |
| `BM25Index.stats()` | 返回片段数、词表大小、总词元数、平均长度、参数 |
| `load_chunks(db_path)` | 从 SQLite `chunks` 表连接 `documents` 表读取片段 |
| `build_bm25_index(db_path)` | 读取数据库并构建索引 |
| 命令行 | `python src/bm25.py "问题" -k 5`；`--stats`；`--db`、`--k1`、`--b` 可调 |

实现细节：

- 查询词会去重（`dict.fromkeys`），避免同一个词在问题里重复出现导致得分翻倍；
- 得分相同时按片段原始顺序排列，保证结果可复现；
- 只返回 `score > 0` 的片段；查询词全都不在索引里时返回空列表；
- `k1` 必须 ≥ 0，`b` 必须位于 `[0, 1]`，否则抛 `ValueError`；
- 全部使用标准库（`math`、`re`、`sqlite3`、`argparse`、`collections`），不新增依赖。

## 5. 实测数据（1483 个片段）

在 `data/kb.db` 上实测：

| 指标 | 数值 |
|---|---|
| 片段数 | 1483 |
| 词表大小 | 4195 |
| 总词元数 | 127692 |
| 平均片段长度 | 86.1 词 |
| 加载数据库 | 约 5 ms |
| 构建索引 | 约 63 ms |
| 单次查询（Top-5） | 中位数约 1.5 ms，最大约 3 ms |

命令行示例：

```text
$ python src/bm25.py --stats
片段数：1483，词表大小：4195，总词元：127692，平均片段长度：86.1
参数：k1=1.50，b=0.75

$ python src/bm25.py "How do I upload a file?" -k 3
[1] 得分 13.491   文件 tutorial/request-files.md
    小节 Request Files > File Parameters with UploadFile > UploadFile
...
```

## 6. 测试覆盖

`tests/test_bm25.py` 共 23 个用例，覆盖：

- 分词：大小写与标点、下划线拆分、驼峰拆分、空输入；
- 排序：多词匹配优先、词频更高得分更高、短片段得分更高、稀有词 IDF 更高；
- 边界：查询词重复不重复计分、`top_k` 截断、无匹配返回空、`k <= 0`、空索引、非法 `k1`/`b`；
- 统计：`stats()` 字段与数值；
- 数据库：临时 SQLite 库验证 `load_chunks()` 的连接与排序、`build_bm25_index()` 检索；
- 命令行：正常检索输出、`--stats`、缺少查询词、数据库不存在。

运行方式：

```bash
python -m unittest discover tests -v
```

当前全仓库共 28 个测试（原有 5 个 + 本模块 23 个），全部通过。

## 7. 设计取舍与已知局限

- **纯 Python、不新增依赖**：1483 个片段规模很小，建索引约 63 ms、查询约 1.5 ms，足够用；也便于在无网络环境运行单测。
- **索引放内存**：每次进程启动重新构建，省去持久化与同步问题；后续若片段规模上万，可考虑缓存。
- **不做词干还原**：`header` 与 `headers` 会被当成两个词；当前评测集用子串判定，影响有限。若后续需要，可加入轻量后缀归一（如简单去 `-s`/`-es`）并补测试。
- **无中文分词**：语料是 FastAPI 英文文档，当前分词只针对英文与代码标识符；若扩展到中文语料需另加分词器。
- **标题权重**：标题与正文同样参与词频统计，没有单独加权；后续可通过重复标题或字段权重改进。
