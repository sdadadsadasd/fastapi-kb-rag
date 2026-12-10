# fastapi-kb-rag

开源软件基础 2026 大作业：面向 FastAPI 文档的 RAG 知识库（预演版）

以 FastAPI 官方文档为语料，构建一个最小可用的检索增强生成（RAG）系统：
文档采集 → 切分 → 向量化 → 检索 → 带引用的回答 → 评测。

## 定位

本项目是 **RAG 最小闭环的工程预演**，不追求模型创新，追求三件事：

1. 全链路能跑通、能复现
2. 指标可量化（Recall@5、引用准确率）
3. 每个工程取舍能说清理由

## 技术栈

| 环节 | 选型 |
|---|---|
| 语料 | `tiangolo/fastapi` 的 `docs/en/docs/**/*.md`（约 150 篇） |
| 生成模型 | `qwen-plus`（阿里云百炼，OpenAI 兼容接口） |
| 向量模型 | `text-embedding-v3`，1024 维 |
| 存储 | SQLite |
| 检索 | numpy 余弦相似度 Top-5（数据量 < 1 万，不引入向量数据库） |
| 评测 | 20 条人工标注问题，Recall@5 + 引用准确率 |

## 目录结构

```
fastapi-kb-rag/
├── src/                # 采集、切分、索引、检索、问答
├── notebooks/          # 评测与探索性分析
├── data/               # 本地数据（raw 与 db 不入库）
├── figures/            # 论文用图
├── thesis/             # LaTeX 论文（DLUT-thesis 模板）
├── docs/               # 设计与过程记录
├── requirements.txt
├── .env.example
└── README.md
```

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
# 在 .env 中填入 DASHSCOPE_API_KEY

python src/verify_api.py
```

## 进度

- [x] 仓库初始化
- [ ] API 连通性验证（chat + embedding）
- [ ] 文档采集与本地缓存
- [ ] 切分与向量化入库
- [ ] 向量检索
- [ ] 生成与引用溯源
- [ ] 评测集与指标
- [ ] 论文撰写与排版

## 课程信息

- 课程：开源软件基础（2026）
- 截止：2027-01-01
- 文档格式：LaTeX，`DLUT-thesis` 模板
