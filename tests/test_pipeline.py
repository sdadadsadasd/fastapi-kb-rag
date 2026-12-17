"""单元测试（unittest）。
运行：在项目根目录执行  python -m unittest discover tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from build_index import split_markdown   # noqa: E402
from retrieve import cosine              # noqa: E402


class TestSplit(unittest.TestCase):
    def test_short_doc(self):
        chunks = split_markdown("# 标题\n\n这是一段正文。\n")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0], "标题")
        self.assertIn("这是一段正文", chunks[0][1])

    def test_code_block_kept_whole(self):
        text = "# T\n\n## A\n\n```python\nprint(1)\n\nprint(2)\n```\n"
        chunks = split_markdown(text)
        joined = "\n".join(c[1] for c in chunks)
        self.assertIn("print(1)", joined)
        self.assertIn("print(2)", joined)

    def test_heading_path(self):
        chunks = split_markdown("# 顶层\n\n## 二级\n\n内容\n")
        self.assertTrue(chunks[0][0].endswith("二级"))


class TestCosine(unittest.TestCase):
    def test_same_vector(self):
        a = np.array([1.0, 0.0])
        self.assertAlmostEqual(cosine(a, a), 1.0, places=5)

    def test_orthogonal(self):
        a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        self.assertAlmostEqual(cosine(a, b), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
