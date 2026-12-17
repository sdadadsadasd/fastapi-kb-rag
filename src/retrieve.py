"""第 4 个脚本：把问题变成向量，找出最相似的 5 个片段。
用法：python src/retrieve.py "你的问题"
"""
import os
import sys

import numpy as np
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from build_index import DB_PATH, Document, qwerty

load_dotenv()

BASE_URL = os.environ["DASHSCOPE_BASE_URL"]
API_KEY = os.environ["DASHSCOPE_API_KEY"]
EMBED_MODEL = os.environ["EMBED_MODEL"]
EMBED_DIM = int(os.environ["EMBED_DIM"])


def embed_query(text):
    """把问题变成向量。"""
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


def search(query, k=5):
    """返回最相似的 k 个片段：[(相似度, 文件路径, 小节, 正文), ...]"""
    if not os.path.exists(DB_PATH):
        raise SystemExit("还没有数据库 data/kb.db，请先运行：python src/build_index.py")

    q = embed_query(query)
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with Session(engine) as s:
        rows = s.execute(
            select(Document.path, qwerty.heading_path, qwerty.text, qwerty.vec)
            .join(Document, qwerty.doc_id == Document.id)
        ).all()

    scored = []
    for path, hp, text, blob in rows:
        v = np.frombuffer(blob, dtype=np.float32)
        scored.append((cosine(q, v), path, hp, text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def main():
    if len(sys.argv) < 2:
        print('用法：python src/retrieve.py "你的问题"')
        return
    hits = search(sys.argv[1])
    for i, (score, path, hp, text) in enumerate(hits, 1):
        print(f"\n[{i}] 相似度 {score:.3f}   文件 {path}")
        print(f"    小节 {hp}")
        snippet = text[:200].replace("\n", " ")
        print("    " + snippet + (" …" if len(text) > 200 else ""))


if __name__ == "__main__":
    main()