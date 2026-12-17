"""第 5 个脚本：检索 + 让大模型生成带引用的回答。
用法：python src/answer.py "你的问题"
"""
import os
import sys

import requests
from dotenv import load_dotenv

from retrieve import search

load_dotenv()

BASE_URL = os.environ["DASHSCOPE_BASE_URL"]
API_KEY = os.environ["DASHSCOPE_API_KEY"]
CHAT_MODEL = os.environ["CHAT_MODEL"]

PROMPT = """你是 FastAPI 文档助手。请只根据下面的资料回答问题。

资料：
{contexts}

问题：{question}

要求：
1. 只使用资料中的内容回答；资料里没有相关内容时，直接回答"资料中没有找到相关内容"。
2. 每句结论后面用 [编号] 标出依据，例如 [1]。
3. 用中文回答。
"""


def build_contexts(hits):
    """把检索到的片段排成带编号的资料文本。"""
    blocks = []
    for i, (score, path, hp, text) in enumerate(hits, 1):
        blocks.append(f"[{i}] 来源：{path} > {hp}\n{text}")
    return "\n\n".join(blocks)


def ask_llm(prompt):
    """把提示词发给生成模型，返回它的回答文本。"""
    r = requests.post(
        BASE_URL + "/chat/completions",
        headers={"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"},
        json={"model": CHAT_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def answer(question, k=5):
    """一次完整问答：检索 -> 拼提示词 -> 调模型。返回 (回答, 检索结果)。"""
    hits = search(question, k=k)
    reply = ask_llm(PROMPT.format(contexts=build_contexts(hits), question=question))
    return reply, hits


def main():
    if len(sys.argv) < 2:
        print('用法：python src/answer.py "你的问题"')
        return
    reply, hits = answer(sys.argv[1])
    print("=== 回答 ===")
    print(reply)
    print("\n=== 引用来源 ===")
    for i, (score, path, hp, text) in enumerate(hits, 1):
        print(f"[{i}] {path} > {hp}  (相似度 {score:.3f})")


if __name__ == "__main__":
    main()