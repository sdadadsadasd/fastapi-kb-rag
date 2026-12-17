"""第 2 个脚本：下载 FastAPI 英文文档到 data/raw/docs/。
运行：python src/collect.py
"""
import os
import time
import zipfile

import requests

ZIP_URL = "https://codeload.github.com/fastapi/fastapi/zip/refs/heads/master"
ZIP_PATH = "data/raw/fastapi-master.zip"
DOCS_DIR = "data/raw/docs"
PREFIX = "docs/en/docs/"
SKIP = {"release-notes.md", "_llm-test.md"}   # release-notes 太长占一半片段；_llm-test 是翻译测试样例


def retry(times=3, wait=5):
    """装饰器：被它装饰的函数出错时会自动重试 times 次。"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            for i in range(times):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"  第 {i + 1} 次失败：{e}")
                    if i < times - 1:
                        time.sleep(wait)
            raise RuntimeError(f"{func.__name__} 重试 {times} 次仍然失败")
        return wrapper
    return decorator


@retry(times=3, wait=5)
def download_zip():
    """下载 FastAPI 仓库的压缩包，保存到 data/raw/。"""
    os.makedirs("data/raw", exist_ok=True)
    r = requests.get(ZIP_URL, timeout=600)
    r.raise_for_status()
    with open(ZIP_PATH, "wb") as f:
        f.write(r.content)
    print(f"已下载：{ZIP_PATH}，约 {len(r.content) / 1024 / 1024:.1f} MB")


def extract_docs():
    """从压缩包里只取出 docs/en/docs/ 下的 .md 文件。"""
    added, skipped = 0, 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = [n for n in z.namelist() if PREFIX in n and n.endswith(".md")]
        names = [n for n in names if n.split(PREFIX, 1)[1] not in SKIP]
        print(f"压缩包里共有 {len(names)} 篇英文文档（已排除 {len(SKIP)} 个无关文件）")
        for name in names:
            rel = name.split(PREFIX, 1)[1]          # 例如 tutorial/path-params.md
            target = os.path.join(DOCS_DIR, rel)
            if os.path.exists(target):              # 已经有了就跳过
                skipped += 1
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(z.read(name))
            added += 1
    print(f"提取完成：新增 {added} 篇，跳过已存在 {skipped} 篇")
    print("文档位置：", os.path.abspath(DOCS_DIR))


def main():
    if not os.path.exists(ZIP_PATH):
        print("开始下载 FastAPI 压缩包（约 20 MB，需要几分钟）……")
        download_zip()
    else:
        print("压缩包已存在，跳过下载")
    extract_docs()


if __name__ == "__main__":
    main()