"""第 6 个脚本：用评测集衡量检索效果（Recall@5）。

运行：
    python src/eval.py                    # 默认向量检索
    python src/eval.py --mode vector
    python src/eval.py --mode bm25
    python src/eval.py --mode hybrid

评测集：data/eval_set.csv，两列 question,gold（gold 是正确片段里应出现的关键词）
"""
import argparse
import csv

from retrieve import search

MODES = ("vector", "bm25", "hybrid")


def is_hit(gold, hits):
    """gold 关键词出现在任意一条 Top-K 结果的「路径 + 小节 + 正文」中即命中。"""
    gold = gold.strip().lower()
    return any(
        gold in (path + " " + hp + " " + text).lower()
        for _, path, hp, text in hits
    )


def evaluate(rows, mode="vector", k=5):
    """逐题检索并判定，返回 [(序号, 问题, 是否命中), ...]。"""
    results = []
    for i, row in enumerate(rows, 1):
        hits = search(row["question"], k=k, mode=mode)
        results.append((i, row["question"], is_hit(row["gold"], hits)))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="检索评测（Recall@5）")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="vector",
        help="检索模式：vector（默认）/ bm25 / hybrid",
    )
    args = parser.parse_args(argv)

    with open("data/eval_set.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("评测集为空")
        return

    print(f"模式：{args.mode}")
    results = evaluate(rows, mode=args.mode, k=5)
    hit = 0
    for i, question, ok in results:
        hit += 1 if ok else 0
        print(f"[{i:02d}] {'命中' if ok else '未命中'}  {question}")

    print(f"\nRecall@5 = {hit}/{len(rows)} = {hit / len(rows):.1%}")


if __name__ == "__main__":
    main()
