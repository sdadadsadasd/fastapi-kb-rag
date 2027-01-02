[![CI](https://github.com/sdadadsadasd/fastapi-kb-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sdadadsadasd/fastapi-kb-rag/actions/workflows/ci.yml)

# FastAPI 文档检索增强问答系统

开源软件基础课程设计。以 FastAPI 官方文档为语料，实现一个检索增强生成（RAG）问答系统：用户用自然语言提问，系统先在文档中检索相关片段，再交由大语言模型生成带来源引用的答案。项目覆盖文档采集、文本切分、向量化索引、相似度检索、答案生成与效果评测的完整链路。

## 项目要解决什么问题

大语言模型的参数是训练时固定的，它不了解一个项目最新版本的文档，也容易在细节上"编造"答案。RAG 的做法是先把相关文档找出来，再把原文和问题一起交给模型，让模型"看着材料回答"。这样答案更准确，而且每句话都能追溯到出处。

本项目用 FastAPI 文档做实验语料，把这套流程完整实现一遍，并用指标衡量它做得好不好。

## 系统流程

```
GitHub 文档 ──→ 采集与清洗 ──→ 按标题切分 ──→ 向量化 ──→ 索引
                                                        │
用户提问 ──→ 查询向量化 ──→ 相似度检索 Top-k ←──────────┘
                                    │
                          上下文组装 ──→ 大模型生成 ──→ 带引用的答案

```

## 技术栈

| 环节 | 选型 |
|---|---|
| 语言 | Python 3.10+ |
| 语料 | `fastapi/fastapi` 的 `docs/en/docs/**/*.md`（157 篇，排除 changelog 与测试样例） |
| 生成模型 | `qwen-plus`（阿里云百炼，OpenAI 兼容接口） |
| 向量模型 | `text-embedding-v3`，1024 维 |
| 存储 | SQLite |
| 检索 | numpy 余弦相似度 Top-5 |
| 评测 | 10 条人工标注问题，Recall@5 |
| 测试 | unittest（标准库） |

## 目录结构

```
fastapi-kb-rag/
├── src/                # 源代码：连通验证、采集、建索引、检索、问答
├── tests/              # 单元测试（unittest）
├── data/               # 本地数据（raw 与 db 不入库）
├── thesis/             # LaTeX 论文（含插图）
├── requirements.txt    # 依赖清单
├── .env.example        # 配置模板（不含密钥）
└── README.md
```

数据库 `data/kb.db` 中存放两张表：`documents`（文档）、`chunks`（切分后的文档片段，对应 SQLAlchemy ORM 类 `Chunk`；向量以字节形式存在该表的 `vec` 列）。数据库文件不入库。

## 快速开始

以下步骤在 Windows 上从零开始，每一步都写明了**在哪里执行、做什么、成功的标志是什么**。请按顺序做，前一步成功再做下一步。

### 准备：确认三样东西

| 需要 | 怎么确认 | 没有的话 |
|---|---|---|
| Python 3.10 或更高 | 打开终端，输入 `py --version`，应显示 `Python 3.13.x` 之类 | 去 python.org 下载安装，安装时勾选 **Add python.exe to PATH** |
| Git | 终端输入 `git --version`，应显示版本号 | 去 git-scm.com 下载安装 |
| 阿里云百炼 API Key | 见下文第 4 步 | 注册阿里云账号，开通百炼，创建 Key |

**终端怎么打开**：在项目文件夹的空白处右键，选择 **Open Git Bash here**（Windows 11 可能要先点"显示更多选项"）。下文的命令都在这个窗口里输入，一行一行地敲，每敲完一行按回车。

### 第 1 步：进入项目文件夹

```bash
cd /d/开源/fastapi-kb-rag
```

路径换成你电脑上项目实际所在的位置。成功的标志：没有任何报错。

### 第 2 步：创建虚拟环境

```bash
py -m venv .venv
```

**这是什么**：虚拟环境是本项目专属的一个"Python 小房间"，项目用到的第三方库都装在里面，不会和电脑上其他 Python 程序互相干扰。

**成功的标志**：项目文件夹里多出一个 `.venv` 文件夹。

### 第 3 步：激活虚拟环境

```bash
source .venv/Scripts/activate
```

**成功的标志**：命令行最前面出现 `(.venv)` 字样，例如 `(.venv) a'su's@电脑 fastapi-kb-rag $`。

> **重要**：以后每次重新打开终端，都要重新执行第 1 步和第 3 步。看到 `(.venv)` 才说明接下来的命令是在项目环境里运行的。

如果你用的是 PowerShell，命令是 `.venv\Scripts\Activate.ps1`；用 CMD 则是 `.venv\Scripts\activate.bat`。

### 第 4 步：安装项目依赖

```bash
pip install -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

**这是什么**：`requirements.txt` 列出了项目需要的第三方库，这条命令把它们一次装齐。`-i` 后面是国内镜像地址，下载更快。

**成功的标志**：最后一行是 `Successfully installed ...`。

### 第 5 步：配置 API Key

API Key 相当于调用阿里云模型服务的"通行证"，是一串以 `sk-` 开头的字符。

1. 获取：登录阿里云百炼控制台，在右上角「API-KEY」中创建一个 Key 并复制
2. 从模板复制一份配置文件：

   ```bash
   cp .env.example .env
   ```

3. 打开并填写：

   ```bash
   notepad .env
   ```

   找到 `DASHSCOPE_API_KEY=` 这一行，把你的 Key 粘贴到等号后面并保存。形如：

   ```
   DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx
   ```

   等号两边不要加空格或引号。其余行保持默认即可。

> `.env` 里存着密钥，它已被 `.gitignore` 排除，不会被上传到 GitHub。请不要手动把它加入版本控制，也不要把它发给别人。

### 第 6 步：验证配置是否正确

复制下面这一整行到终端并回车：

```bash
python -c "import os, requests; from dotenv import load_dotenv; load_dotenv(); r = requests.post(os.environ['DASHSCOPE_BASE_URL'] + '/embeddings', headers={'Authorization': 'Bearer ' + os.environ['DASHSCOPE_API_KEY']}, json={'model': os.environ['EMBED_MODEL'], 'input': 'hello', 'dimensions': int(os.environ['EMBED_DIM'])}); print('状态码:', r.status_code, '| 向量维度:', len(r.json()['data'][0]['embedding']))"
```

**这是什么**：这条命令读取 `.env`，把单词 `hello` 发给向量模型，再把返回的向量打印出来。

**成功的标志**：

```
状态码: 200 | 向量维度: 1024
```

看到这一行，说明环境、Key、网络三样全部打通，可以开始开发了。如果不符合，请看下文「常见问题」。

## 开发路线

按下面的顺序逐个完成，每完成一项就在这里打勾。每一项都是独立可验证的，完成标志达标后再进入下一项。

| # | 文件 | 负责什么 | 完成标志 |
|---|---|---|---|
| 1 | `src/verify_api.py` | 读取 `.env`，分别调用一次生成模型和向量模型，打印结果 | 两个接口都返回 200 |
| 2 | `src/collect.py` | 下载 FastAPI 仓库压缩包，提取英文文档到 `data/raw/docs/` | 文件夹里有 150 多个 `.md` 文件 |
| 3 | `src/build_index.py` | 把文档切成片段，调用向量模型，写入 SQLite 片段表 `chunks` | `data/kb.db` 建好，约 1500 条片段 |
| 4 | `src/retrieve.py` | 把问题变成向量，按余弦相似度找出最相关的 5 个片段 | 输入一个问题，返回 5 条带文件路径的片段 |
| 5 | `src/answer.py` | 把片段和问题拼成提示词交给生成模型，输出带编号引用的答案 | 答案中的每个引用都能在检索结果里找到原文 |
| 6 | `src/eval.py` | 用 10 条标注问题（`data/eval_set.csv`）计算 Recall@5 | 输出 Recall@5 百分比 |
| 7 | `tests/test_pipeline.py` | 用 `unittest` 编写单元测试：切分、余弦相似度 | `python -m unittest discover tests` 全部通过 |
| 8 | `thesis/` | 使用 `DLUT-thesis` 模板撰写论文 | XeLaTeX 编译出 PDF |

## 评测方案

评测集 `data/eval_set.csv` 包含 10 条问题，每行两列：

| 列 | 含义 |
|---|---|
| `question` | 英文问题，例如 `How do I read query parameters with default values?` |
| `gold` | 正确片段里应当出现的关键词，例如 `Query` |

指标定义：

- **Recall@5**：gold 关键词出现在检索前 5 条结果中的问题比例，由 `src/eval.py` 计算

## 关键设计取舍

- **切分粒度 900 字符**：过短丢失上下文，过长稀释语义。900 字符约对应文档的一个二级小节，边界与标题结构天然对齐；单个代码块超出上限时整体保留，不做截断。
- **不引入向量数据库**：全量约 1500 个片段，numpy 暴力检索延迟低于 50 ms，引入 FAISS 或 Chroma 只会增加部署复杂度。
- **不使用 LangChain 等编排框架**：链路只有五步，手写约 570 行即可，逻辑透明、出错可定位，也便于在论文中说明每个环节的实现。
- **按标题树切分并保留代码块**：FastAPI 文档的代码示例是其核心内容，切分时必须整块保留，否则示例会被截断失去意义。

## 常见问题

**输入 `py` 提示"不是内部或外部命令"**
Python 没有安装，或者安装时没有勾选 "Add python.exe to PATH"。重新安装 Python 并勾选该选项。

**激活虚拟环境时报错 "cannot be loaded because running scripts is disabled"**
这是 PowerShell 的脚本权限限制。改用 Git Bash 或 CMD 激活，或者在 PowerShell 中执行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

**安装依赖很慢或超时**
确认命令末尾带了 `-i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple`。

**验证时状态码是 401**
Key 不对或没有填。打开 `.env` 检查 `DASHSCOPE_API_KEY=` 后面是否粘贴完整，等号后面有没有多余的空格或引号。

**验证时状态码是 429**
请求过于频繁被暂时限流，等几秒再试。

**运行时报 400 / Arrearage（欠费）**
阿里云账户余额不足或免费额度用尽。登录阿里云百炼控制台查看额度并充值，恢复后重跑即可。

**验证时提示 `KeyError: 'DASHSCOPE_API_KEY'`**
说明 `.env` 文件没有被读到。确认项目根目录存在 `.env`（不是 `.env.txt`），并且里面有一行 `DASHSCOPE_API_KEY=`（键名不要拼错）。

**怎么确认 `.env` 没有被上传**
执行 `git status`，列表里不应该出现 `.env`。

## 课程信息

- 课程：开源软件基础（2026）
- 截止日期：2027-01-01
- 文档格式：LaTeX，`DLUT-thesis` 模板
- 提交材料：GitHub 仓库源码、LaTeX 论文（电子版 + 纸质版）
