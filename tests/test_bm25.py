"""BM25 检索模块的单元测试（unittest）。

运行：在项目根目录执行  python -m unittest discover tests -v
不依赖 DashScope Key，也不依赖 data/kb.db（用临时小库验证读取逻辑）。
"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from bm25 import BM25Index, build_bm25_index, load_chunks, main, tokenize  # noqa: E402


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(
            tokenize("Hello, World! It's FastAPI."),
            ["hello", "world", "it", "s", "fast", "api"],
        )

    def test_snake_case_split(self):
        self.assertEqual(tokenize("path_params"), ["path", "params"])

    def test_camel_case_split(self):
        tokens = tokenize("HTTPException OAuth2PasswordBearer")
        self.assertIn("http", tokens)
        self.assertIn("exception", tokens)
        self.assertIn("password", tokens)
        self.assertIn("bearer", tokens)

    def test_empty_input(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize("   !!!   "), [])


class TestBM25Search(unittest.TestCase):
    def test_ranking_prefers_more_matches(self):
        index = BM25Index.from_texts([
            "path parameter path parameter path parameter",
            "path parameter is a function parameter",
            "upload file with multipart",
        ])
        hits = index.search("path parameter", k=5)
        self.assertEqual(len(hits), 2)
        self.assertIn("path parameter path parameter", hits[0][1]["text"])

    def test_term_frequency_increases_score(self):
        index = BM25Index.from_texts(["error error error", "error"])
        hits = index.search("error", k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][1]["text"], "error error error")

    def test_shorter_document_scores_higher(self):
        index = BM25Index.from_texts([
            "python",
            "python " + " ".join("extra" for _ in range(20)),
        ])
        hits = index.search("python", k=2)
        self.assertEqual(hits[0][1]["text"], "python")

    def test_rare_term_has_higher_idf(self):
        index = BM25Index.from_texts([
            "common rare",
            "common",
            "common",
            "common",
        ])
        self.assertGreater(index.idf["rare"], index.idf["common"])
        hits = index.search("rare", k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1]["text"], "common rare")

    def test_duplicate_query_terms_not_double_counted(self):
        index = BM25Index.from_texts(["path parameter", "upload file"])
        once = index.search("path", k=1)[0][0]
        twice = index.search("path path path", k=1)[0][0]
        self.assertAlmostEqual(once, twice, places=10)

    def test_heading_path_is_indexed(self):
        docs = [{
            "id": 1,
            "path": "tutorial/path-params.md",
            "heading_path": "Path Parameters",
            "text": "Declare the type of a parameter.",
        }]
        index = BM25Index(docs)
        hits = index.search("parameters", k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][1]["path"], "tutorial/path-params.md")

    def test_top_k_limit(self):
        index = BM25Index.from_texts(["python a", "python b", "python c"])
        self.assertEqual(len(index.search("python", k=2)), 2)
        self.assertEqual(len(index.search("python", k=5)), 3)

    def test_no_match_returns_empty(self):
        index = BM25Index.from_texts(["path parameter", "upload file"])
        self.assertEqual(index.search("zzzzzz"), [])

    def test_non_positive_k(self):
        index = BM25Index.from_texts(["path parameter"])
        self.assertEqual(index.search("path", k=0), [])
        self.assertEqual(index.search("path", k=-1), [])

    def test_empty_index(self):
        index = BM25Index([])
        self.assertEqual(index.search("path"), [])
        stats = index.stats()
        self.assertEqual(stats["n_docs"], 0)
        self.assertEqual(stats["avgdl"], 0.0)

    def test_stats(self):
        index = BM25Index.from_texts(["a b", "a c"], k1=1.2, b=0.5)
        stats = index.stats()
        self.assertEqual(stats["n_docs"], 2)
        self.assertEqual(stats["total_tokens"], 4)
        self.assertAlmostEqual(stats["avgdl"], 2.0)
        self.assertEqual(stats["vocab_size"], 3)
        self.assertAlmostEqual(stats["k1"], 1.2)
        self.assertAlmostEqual(stats["b"], 0.5)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            BM25Index([], k1=-1)
        with self.assertRaises(ValueError):
            BM25Index([], b=1.2)
        with self.assertRaises(ValueError):
            BM25Index([], b=-0.1)


class TestLoadFromSQLite(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        conn = sqlite3.connect(self.db_path)
        conn.executescript(
            """
            CREATE TABLE documents (id INTEGER PRIMARY KEY, path TEXT, title TEXT);
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY, doc_id INTEGER, heading_path TEXT, text TEXT
            );
            INSERT INTO documents VALUES (1, 'tutorial/path-params.md', 'Path');
            INSERT INTO documents VALUES (2, 'tutorial/query-params.md', 'Query');
            INSERT INTO chunks VALUES (
                10, 1, 'Path Parameters > Types',
                'Declare a path parameter with a type.'
            );
            INSERT INTO chunks VALUES (
                11, 2, 'Query Parameters',
                'Read query parameters with default values.'
            );
            """
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_load_chunks_join_and_order(self):
        chunks = load_chunks(self.db_path)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["id"], 10)
        self.assertEqual(chunks[0]["path"], "tutorial/path-params.md")
        self.assertEqual(chunks[0]["heading_path"], "Path Parameters > Types")
        self.assertIn("path parameter", chunks[0]["text"])
        self.assertEqual(chunks[1]["doc_id"], 2)

    def test_build_bm25_index_from_db(self):
        index = build_bm25_index(self.db_path)
        hits = index.search("query parameters", k=5)
        self.assertTrue(hits)
        self.assertEqual(hits[0][1]["path"], "tutorial/query-params.md")

    def test_load_missing_db(self):
        with self.assertRaises(FileNotFoundError):
            load_chunks(self.db_path + ".missing")

    def test_cli_search(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["path parameter", "--db", self.db_path, "-k", "2"])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("得分", out)
        self.assertIn("tutorial/path-params.md", out)
        self.assertNotIn("tutorial/query-params.md", out)

    def test_cli_stats(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--stats", "--db", self.db_path])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("片段数：2", out)
        self.assertIn("词表大小", out)

    def test_cli_without_query_prints_help(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--db", self.db_path])
        self.assertEqual(code, 1)
        self.assertIn("usage", buf.getvalue().lower())

    def test_cli_missing_db(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["path", "--db", self.db_path + ".missing"])
        self.assertEqual(code, 1)
        self.assertIn("找不到数据库", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
