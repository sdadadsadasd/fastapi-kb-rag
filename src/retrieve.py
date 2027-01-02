"""检索脚本：支持向量检索、BM25 检索与 RRF 混合检索。

用法：
    python src/retrieve.py "你的问题"
    python src/retrieve.py "你的问题" --mode vector
    python src/retrieve.py "你的问题" --mode bm25 -k 5
    python src/retrieve.py "你的问题" --mode hybrid -k 5
"""
import argparse
import os

import numpy as np
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from bm25 import build_bm25_index
from build_index import DB_PATH, Document, Chunk

load_dotenv()

# 允许在未配置 API Key 时导入本模块（例如 CI 里跑不联网的单元测试）；
# 真正调用接口前再检查配置，缺失时给出明确提示。
BASE_URL = os.environ.get("DASHSCOPE_BASE_URL", "")
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "1024"))

MODES = ("vector", "bm25", "hybrid")
RRF_K = 60            # RRF 公式中的平滑常数
CANDIDATE_N = 20      # 混合检索时每一路各取的候选数


def embed_query(text):
    """把问题变成向量。"""
    if not BASE_URL or not API_KEY:
        raise RuntimeError(
            "缺少 DashScope 配置（DASHSCOPE_BASE_URL / DASHSCOPE_API_KEY），请检查 .env"
        )
    r = requests.post(
        BASE_URL + "/embeddings",
        headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"},
        json={"model": EMBED_MODEL, "input": [text], "dimensions": EMBED_DIM, "encoding_format": "float"},
        timeout=60,
    )
    r.raise_for_status()
    return np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)


def cosine(a, b):
    """余弦相似度：两个向量夹角有多小，取值 -1 到 1，越大越相似。"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _vector_candidates(query, n):
    """向量检索候选：[(余弦得分, chunk_id, path, heading_path, text), ...]。"""
    q = embed_query(query)
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with Session(engine) as s:
        rows = s.execute(
            select(Chunk.id, Document.path, Chunk.heading_path, Chunk.text, Chunk.vec)
            .join(Document, Chunk.doc_id == Document.id)
        ).all()

    scored = []
    for cid, path, hp, text, blob in rows:
        v = np.frombuffer(blob, dtype=np.float32)
        scored.append((cosine(q, v), cid, path, hp, text))
    # 保持与改造前一致的排序方式：只按得分降序，得分相同时维持数据库顺序
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:n]


def rrf_fuse(rankings, k=RRF_K, top_n=5):
    """Reciprocal Rank Fusion：把多路有序结果融合成一个排序。

    rankings 是若干路结果，每一路是 [(key, item), ...] 的有序列表（从第 1 名开始）。
    对每个 key：score = Σ 1 / (k + rank)。返回 [(score, key, item), ...]，按得分降序；
    同分时按「最好名次」再按 key 升序排列，保证结果稳定。
    """
    scores = {}
    best_rank = {}
    items = {}

    for ranking in rankings:
        for rank, (key, item) in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in best_rank or rank < best_rank[key]:
                best_rank[key] = rank
            items.setdefault(key, item)

    ordered = sorted(scores, key=lambda key: (-scores[key], best_rank[key], key))
    return [(scores[key], key, items[key]) for key in ordered[:top_n]]


def search(query, k=5, mode="vector"):
    """检索最相关的 k 个片段：[(得分, 文件路径, 小节, 正文), ...]。

    mode 取 vector（向量余弦）、bm25（关键词 BM25）或 hybrid（两路 RRF 融合）。
    """
    if mode not in MODES:
        raise ValueError(f"未知检索模式：{mode}，可选：{', '.join(MODES)}")
    if not os.path.exists(DB_PATH):
        raise SystemExit("还没有数据库 data/kb.db，请先运行：python src/build_index.py")
    if k <= 0:
        return []

    if mode == "vector":
        hits = _vector_candidates(query, k)
        return [(score, path, hp, text) for score, _, path, hp, text in hits]

    if mode == "bm25":
        index = build_bm25_index(DB_PATH)
        hits = index.search(query, k=k)
        return [(score, d["path"], d["heading_path"], d["text"]) for score, d in hits]

    # hybrid：向量与 BM25 各取 CANDIDATE_N 个候选，用 RRF 融合
    vector_hits = _vector_candidates(query, CANDIDATE_N)
    vector_rank = [
        (cid, (path, hp, text))
        for _, cid, path, hp, text in vector_hits
    ]

    index = build_bm25_index(DB_PATH)
    bm25_hits = index.search(query, k=CANDIDATE_N)
    bm25_rank = [
        (d["id"], (d["path"], d["heading_path"], d["text"]))
        for _, d in bm25_hits
    ]

    fused = rrf_fuse([vector_rank, bm25_rank], k=RRF_K, top_n=k)
    return [(score, item[0], item[1], item[2]) for score, _, item in fused]


def main(argv=None):
    parser = argparse.ArgumentParser(description="FastAPI 文档片段检索")
    parser.add_argument("query", nargs="?", help="查询语句")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="返回条数，默认 5")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="vector",
        help="检索模式：vector（默认）/ bm25 / hybrid",
    )
    args = parser.parse_args(argv)

    if not args.query:
        parser.print_help()
        return 1

    hits = search(args.query, k=args.top_k, mode=args.mode)
    labels = {"vector": "相似度", "bm25": "BM25 得分", "hybrid": "RRF 得分"}
    score_fmt = "{:.4f}" if args.mode == "hybrid" else "{:.3f}"
    for i, (score, path, hp, text) in enumerate(hits, 1):
        print(f"\n[{i}] {labels[args.mode]} {score_fmt.format(score)}   文件 {path}")
        print(f"    小节 {hp}")
        snippet = text[:200].replace("\n", " ")
        print("    " + snippet + (" …" if len(text) > 200 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
