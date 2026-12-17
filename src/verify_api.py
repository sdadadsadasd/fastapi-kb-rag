"""第 1 个脚本：验证 API Key 是否可用。
运行：python src/verify_api.py
"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()  # 读取项目根目录下的 .env

BASE_URL = os.environ["DASHSCOPE_BASE_URL"]
API_KEY = os.environ["DASHSCOPE_API_KEY"]
HEADERS = {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}


def check_chat():
    """调用一次生成模型，打印状态码和回复。"""
    r = requests.post(
        BASE_URL + "/chat/completions",
        headers=HEADERS,
        json={
            "model": os.environ["CHAT_MODEL"],
            "messages": [{"role": "user", "content": "用一句话回答：FastAPI 是什么？"}],
            "max_tokens": 60,
        },
        timeout=60,
    )
    print("chat       状态码:", r.status_code)
    if r.status_code == 200:
        print("  回复:", r.json()["choices"][0]["message"]["content"].strip())
    else:
        print("  错误:", r.text[:200])


def check_embedding():
    """调用一次向量模型，打印状态码和向量维度。"""
    r = requests.post(
        BASE_URL + "/embeddings",
        headers=HEADERS,
        json={
            "model": os.environ["EMBED_MODEL"],
            "input": "hello world",
            "dimensions": int(os.environ["EMBED_DIM"]),
        },
        timeout=60,
    )
    print("embedding  状态码:", r.status_code)
    if r.status_code == 200:
        print("  向量维度:", len(r.json()["data"][0]["embedding"]))
    else:
        print("  错误:", r.text[:200])


if __name__ == "__main__":
    check_chat()
    check_embedding()