"""BM25 关键词检索（纯 Python 实现，不依赖第三方库）。

BM25 是信息检索中经典的关键词打分模型：一个片段与查询的相关性，
由「查询词在片段中出现的次数（TF）」「查询词的稀有程度（IDF）」和
「片段长度」三方面共同决定。公式如下（k1=1.5, b=0.75）：

    score(D, Q) = Σ_{t ∈ Q} IDF(t) · tf(t, D) · (k1 + 1)
                  / (tf(t, D) + k1 · (1 - b + b · |D| / avgdl))

    其中 IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

数据来自 SQLite 的 chunks 表（通过 documents 表取文件路径），
索引全部建在内存里，不新增依赖。

用法：
    python src/bm25.py "how do I declare a path parameter" -k 5
    python src/bm25.py --stats
    python src/bm25.py "upload file" --db data/kb.db -k 3
"""
import argparse
import math
import os
import re
import sqlite3
from collections import Counter

DEFAULT_DB = "data/kb.db"
K1 = 1.5
B = 0.75

# 识别驼峰（HTTPException → HTTP Exception）与下划线/标点分隔的标识符
_CAMEL_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_LOWER_UPPER = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """把文本切成小写词元列表。

    处理规则：
    - 统一转小写；
    - 驼峰命名拆开（HTTPException → http / exception）；
    - 下划线拆开（path_params → path / params）；
    - 标点与空白作为分隔符，只保留字母和数字组成的词元。

    这样做的目的：FastAPI 文档里既有自然语言（Path Parameters），
    也有代码标识符（path_params、HTTPException），两种写法都能被同一套索引命中。
    """
    if not text:
        return []
    text = _CAMEL_BOUNDARY.sub(r"\1 \2", text)
    text = _LOWER_UPPER.sub(r"\1 \2", text)
    text = text.replace("_", " ")
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """内存中的 BM25 索引。

    documents 是字典列表，每个字典至少包含 text，可选：
        id / doc_id / path / heading_path
    索引的文本是「heading_path + 空格 + text」，因为小节标题往往包含
    最关键的检索词（例如 “Path Parameters”）。
    """

    def __init__(self, documents, k1=K1, b=B):
        if k1 < 0:
            raise ValueError("k1 不能为负数")
        if not 0 <= b <= 1:
            raise ValueError("b 必须在 0 到 1 之间")

        self.k1 = float(k1)
        self.b = float(b)
        self.documents = list(documents)
        self.n_docs = len(self.documents)

        self.tfs = []          # 每个片段的词频（Counter）
        self.doc_lens = []     # 每个片段的词元总数
        df = Counter()         # 每个词出现在多少个片段中

        for doc in self.documents:
            heading = doc.get("heading_path", "") or ""
            body = doc.get("text", "") or ""
            tokens = tokenize(heading + " " + body)
            tf = Counter(tokens)
            self.tfs.append(tf)
            self.doc_lens.append(len(tokens))
            df.update(tf.keys())

        self.total_tokens = sum(self.doc_lens)
        self.avgdl = self.total_tokens / self.n_docs if self.n_docs else 0.0
        # 加 1 的写法保证 IDF 非负（与 Lucene BM25 一致）
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_texts(cls, texts, **kwargs):
        """用纯文本列表快速建索引（便于测试与实验）。"""
        docs = [
            {"id": i, "path": "", "heading_path": "", "text": text}
            for i, text in enumerate(texts)
        ]
        return cls(docs, **kwargs)

    def _score(self, idx, query_terms):
        """计算第 idx 个片段对查询词列表的 BM25 得分。"""
        dl = self.doc_lens[idx]
        if dl == 0 or self.avgdl == 0:
            return 0.0
        tf = self.tfs[idx]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * freq * (self.k1 + 1) / denom
        return score

    def search(self, query, k=5):
        """返回得分最高的 k 个片段：[(score, document), ...]。

        只返回得分大于 0 的结果；得分相同时按片段原始顺序排列，保证结果稳定。
        """
        if k <= 0 or not self.documents:
            return []
        # 查询词去重，避免同一个词写两遍时得分翻倍
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []

        scored = []
        for idx, doc in enumerate(self.documents):
            score = self._score(idx, query_terms)
            if score > 0:
                scored.append((score, idx, doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(score, doc) for score, _, doc in scored[:k]]

    def stats(self):
        """返回索引统计信息。"""
        return {
            "n_docs": self.n_docs,
            "vocab_size": len(self.idf),
            "total_tokens": self.total_tokens,
            "avgdl": self.avgdl,
            "k1": self.k1,
            "b": self.b,
        }


def load_chunks(db_path=DEFAULT_DB):
    """从 SQLite 读取全部片段（chunks 表连接 documents 表取 path）。"""
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            "找不到数据库 %s，请先运行：python src/build_index.py" % db_path
        )

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.id, c.doc_id, d.path, c.heading_path, c.text
            FROM chunks AS c
            JOIN documents AS d ON c.doc_id = d.id
            ORDER BY c.id
            """
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "id": row[0],
            "doc_id": row[1],
            "path": row[2] or "",
            "heading_path": row[3] or "",
            "text": row[4] or "",
        }
        for row in rows
    ]


def build_bm25_index(db_path=DEFAULT_DB, k1=K1, b=B):
    """读取数据库并构建 BM25 索引。"""
    return BM25Index(load_chunks(db_path), k1=k1, b=b)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="BM25 关键词检索（基于 data/kb.db 的 chunks 表）"
    )
    parser.add_argument("query", nargs="?", help="查询语句")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="返回条数，默认 5")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite 数据库路径")
    parser.add_argument("--k1", type=float, default=K1, help="BM25 参数 k1，默认 1.5")
    parser.add_argument("--b", type=float, default=B, help="BM25 参数 b，默认 0.75")
    parser.add_argument("--stats", action="store_true", help="只打印索引统计信息")
    args = parser.parse_args(argv)

    if not args.stats and not args.query:
        parser.print_help()
        return 1

    try:
        index = build_bm25_index(args.db, k1=args.k1, b=args.b)
    except FileNotFoundError as e:
        print(e)
        return 1

    if args.stats:
        st = index.stats()
        print(
            "片段数：%d，词表大小：%d，总词元：%d，平均片段长度：%.1f"
            % (st["n_docs"], st["vocab_size"], st["total_tokens"], st["avgdl"])
        )
        print("参数：k1=%.2f，b=%.2f" % (st["k1"], st["b"]))
        return 0

    hits = index.search(args.query, k=args.top_k)
    if not hits:
        print("没有匹配结果")
        return 0

    for i, (score, doc) in enumerate(hits, 1):
        print(f"\n[{i}] 得分 {score:.3f}   文件 {doc['path']}")
        print(f"    小节 {doc['heading_path']}")
        snippet = doc["text"][:200].replace("\n", " ")
        print("    " + snippet + (" …" if len(doc["text"]) > 200 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
