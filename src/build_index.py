"""第 3 个脚本：把文档切成片段、向量化，写入 SQLite。
运行：python src/build_index.py
"""
import os
import re
import time

import numpy as np
import requests
from dotenv import load_dotenv
from sqlalchemy import Column, ForeignKey, Integer, LargeBinary, String, Text, create_engine, func, select
from sqlalchemy.orm import Session, declarative_base

load_dotenv()

# 允许在未配置 API Key 时导入本模块（例如 CI 里跑不联网的单元测试）；
# 真正调用接口前再检查配置，缺失时给出明确提示。
BASE_URL = os.environ.get("DASHSCOPE_BASE_URL", "")
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "1024"))

DOCS_DIR = "data/raw/docs"
DB_PATH = "data/kb.db"
MAX_LEN = 900        # 一个片段最多 900 字符
BATCH = 10           # 每次最多送 10 段文本去向量化（接口限制）

engine = create_engine(f"sqlite:///{DB_PATH}")
Base = declarative_base()


class Document(Base):
    """一篇文档。"""
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True)
    path = Column(String, unique=True)     # 相对路径，例如 tutorial/path-params.md
    title = Column(String)


class Chunk(Base):
    """文档片段表。"""
    __tablename__ = "chunks"
    id = Column(Integer, primary_key=True)
    doc_id = Column(Integer, ForeignKey("documents.id"), index=True)
    heading_path = Column(String)          # 所在小节，例如 "Path Parameters > 声明类型"
    text = Column(Text)                    # 片段正文
    char_len = Column(Integer)
    vec = Column(LargeBinary)              # 向量：float32 字节


def split_markdown(text, max_len=MAX_LEN):
    """把一篇 Markdown 按标题切成若干片段，返回 [(heading_path, 片段正文), ...]。"""
    chunks = []          # 结果
    heading_stack = []   # 当前所在的标题路径 [(级别, 标题), ...]
    buf = []             # 当前片段的正文行
    in_code = False      # 是否处在 ``` 代码块里

    def flush():
        """把 buf 里的内容收尾成 1 个或多个片段。"""
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        path = " > ".join(title for _, title in heading_stack) or "(无标题)"
        for piece in cut_long(body, max_len):
            chunks.append((path, piece))

    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith("```"):                 # 代码块围栏：翻转状态
            in_code = not in_code
            buf.append(line)
            continue
        if not in_code and s.startswith("#"):   # 标题行：结束上一个片段
            flush()
            level = len(s) - len(s.lstrip("#"))
            heading_stack = [h for h in heading_stack if h[0] < level]
            title = re.sub(r"\s*\{[^}]*\}\s*$", "", s.lstrip("#").strip())  # 去掉标题尾部的 { #anchor }
            heading_stack.append((level, title))
            continue
        buf.append(line)

    flush()
    return chunks


def split_paragraphs(body):
    """按空行把正文拆成段落；``` 代码块整体算一段。返回 [(段落, 是否代码块), ...]。"""
    parts, cur, in_code = [], [], False

    def flush():
        if cur:
            text = "\n".join(cur).strip()
            cur.clear()
            if text:
                parts.append((text, text.startswith("```")))

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            cur.append(line)
            continue
        if not in_code and not line.strip():      # 空行 = 段落分界（代码块内除外）
            flush()
        else:
            cur.append(line)
    flush()
    return parts


def split_by_lines(text, max_len):
    """把一段太长的文本按行拆成不超过 max_len 的小段。"""
    out, cur = [], ""
    for line in text.splitlines():
        if cur and len(cur) + len(line) + 1 > max_len:
            out.append(cur)
            cur = line
        else:
            cur = line if not cur else cur + "\n" + line
    if cur:
        out.append(cur)
    return out


def cut_long(body, max_len):
    """正文超长时：按段落重拼；超长段落按行拆；代码块保持整块不拆。"""
    if len(body) <= max_len:
        return [body]

    pieces = []
    for text, is_code in split_paragraphs(body):
        if len(text) > max_len and not is_code:
            pieces.extend(split_by_lines(text, max_len))
        else:
            pieces.append(text)

    out, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > max_len:
            out.append(cur)
            cur = p
        else:
            cur = p if not cur else cur + "\n\n" + p
    if cur:
        out.append(cur)
    return out


def embed(texts, tries=5):
    """调用向量模型，把一批文本变成向量；遇到限流会自动等待重试。"""
    if not BASE_URL or not API_KEY:
        raise RuntimeError(
            "缺少 DashScope 配置（DASHSCOPE_BASE_URL / DASHSCOPE_API_KEY），请检查 .env"
        )
    for i in range(tries):
        r = requests.post(
            BASE_URL + "/embeddings",
            headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"},
            json={"model": EMBED_MODEL, "input": texts, "dimensions": EMBED_DIM, "encoding_format": "float"},
            timeout=60,
        )
        if r.status_code == 200:
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        if r.status_code == 429:                # 被限流：等一会儿再试
            time.sleep(2 ** i)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("多次重试后仍然失败")


def main():
    os.makedirs("data", exist_ok=True)
    Base.metadata.create_all(engine)

    files = []
    for root, _, names in os.walk(DOCS_DIR):
        for n in names:
            if n.endswith(".md"):
                files.append(os.path.join(root, n))
    files.sort()

    with Session(engine) as s:
        # 已经入过库的文档（至少有一个片段）就跳过，方便中断后接着跑
        done = set(s.scalars(select(Document.path).where(Document.id.in_(select(Chunk.doc_id)))).all())
        todo = [f for f in files if os.path.relpath(f, DOCS_DIR).replace("\\", "/") not in done]
        print(f"共 {len(files)} 篇文档，本次需要处理 {len(todo)} 篇")

        for i, f in enumerate(todo, 1):
            with open(f, encoding="utf-8") as fp:
                content = fp.read()
            rel = os.path.relpath(f, DOCS_DIR).replace("\\", "/")
            title = os.path.splitext(os.path.basename(f))[0]
            for line in content.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break

            parts = split_markdown(content)          # [(heading_path, text), ...]
            try:
                doc = Document(path=rel, title=title)
                s.add(doc)
                s.flush()                            # flush 之后 doc.id 才有值
                for start in range(0, len(parts), BATCH):
                    batch = parts[start:start + BATCH]
                    vecs = embed([f"{hp}\n{body}" for hp, body in batch])
                    for (hp, body), v in zip(batch, vecs):
                        s.add(Chunk(
                            doc_id=doc.id,
                            heading_path=hp,
                            text=body,
                            char_len=len(body),
                            vec=np.asarray(v, dtype=np.float32).tobytes(),
                        ))
                    time.sleep(0.2)
                s.commit()                           # 一篇文档全部成功才提交
            except Exception as e:
                s.rollback()
                print(f"处理 {rel} 时出错：{e}")
                print("可以修好后重新运行本脚本，已完成的文档不会重复处理")
                raise
            print(f"  [{i}/{len(todo)}] {rel}  切出 {len(parts)} 段")

    print("完成。数据库：data/kb.db")


if __name__ == "__main__":
    main()