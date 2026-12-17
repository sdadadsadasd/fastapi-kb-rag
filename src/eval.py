"""第 6 个脚本：用评测集衡量检索效果（Recall@5）。
运行：python src/eval.py
评测集：data/eval_set.csv，两列 question,gold（gold 是正确片段里应出现的关键词）
"""
import csv

from retrieve import search


def main():
    with open("data/eval_set.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("评测集为空")
        return

    hit = 0
    for i, row in enumerate(rows, 1):
        hits = search(row["question"], k=5)
        gold = row["gold"].strip().lower()
        ok = any(gold in (path + " " + hp + " " + text).lower() for _, path, hp, text in hits)
        hit += 1 if ok else 0
        print(f"[{i:02d}] {'命中' if ok else '未命中'}  {row['question']}")

    print(f"\nRecall@5 = {hit}/{len(rows)} = {hit / len(rows):.1%}")


if __name__ == "__main__":
    main()
