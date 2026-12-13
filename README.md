# AI 知识库问答机器人 chatingAI

## 项目概述

基于大语言模型 API + 检索增强生成（RAG）的智能问答机器人后端，支持多轮对话上下文记忆、向量知识库上传、**交叉编码器重排**与**引用溯源**。前端提供流式渲染的 Web 交互界面。系统采用 FastAPI 框架，通过 `.env` 环境变量管理 API 密钥。

## 核心功能

- **多轮对话记忆**：按 `session_id` 维护独立对话历史，始终保留 system 消息 + 最近 5 轮成对问答 + 当前问题；按 user 定位截断窗口，避免孤立 assistant 污染窗口头部。
- **知识库问答（RAG）**：上传 PDF/TXT 构建 Chroma 向量库，检索时**先向量召回候选 → CrossEncoder 重排 → 取 top-k**。
- **引用溯源**：回答中带 `[编号]` / `【编号】` 引用标记，后端解析后返回 `citations`（含来源文件、块号、相似度、片段）；支持编号范围展开与全角/圈码归一化解析诊断。
- **流式响应（SSE）**：`/chat/stream` 逐 token 流式吐字，`done` 事件携带引用与耗时（first_token_ms / llm_ms / total_ms）。
- **异步文件上传**：`/upload` 返回 202 + `task_id`，后台异步执行 解析→切块→向量化→入库，客户端轮询 `/tasks/{task_id}` 获取进度（pending/parsing/chunking/embedding/ready/failed）。
- **同名覆盖语义**：文件名 NFC 归一化 + lower + strip 作为入库身份，同名重传触发差集删除（新增块 id 稳定哈希，内容不变则幂等）。
- **RESTful API**：核心接口 `/chat`、`/chat/stream`、`/upload`、`/tasks/{task_id}`、`/health`。
- **前端交互**：HTML/JS 实现的聊天界面，支持流式渲染、上传文档并轮询状态、渲染引用卡片。
- **接口自动化测试**：pytest 分层用例（离线/回归/评测）+ Postman + JMeter。
- **评测体系**：`eval/` 金标集（Hit Rate@k、拒答率、Wilson 置信区间、阈值网格扫描）。

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| 后端框架 | FastAPI |
| Web 服务器 | Uvicorn |
| 大模型 API | 智谱 AI（glm-4-flash） |
| 向量数据库 | Chroma（langchain-chroma，cosine 度量） |
| 文本嵌入模型 | BAAI/bge-small-zh-v1.5（512 维，CPU，归一化嵌入） |
| 重排模型 | BAAI/bge-reranker-base（CrossEncoder，CPU） |
| 文本切分 | langchain-text-splitters（chunk=350，overlap=50） |
| PDF 解析 | pypdf |
| 功能自动化测试 | pytest + TestClient + pytest-html |
| 性能/接口测试 | Apache JMeter |
| 接口调试 | Postman |
| 环境变量 | python-dotenv |

## 目录结构

```
chatingAI/
├── backend.py              # FastAPI 主逻辑（接口、LLM 调用、截断、流式 SSE、引用解析）
├── vector_store.py         # 向量库初始化、文档解析/切块/入库、检索、manifest 兼容校验
├── rerank.py               # CrossEncoder 重排层（候选召回 30 → 重排取 top-k；可关闭）
├── frontend.html           # 前端聊天页面（流式渲染、上传轮询、引用卡片）
├── requirements.txt        # Python 依赖列表
├── pytest.ini              # marker（smoke/regression/e2e/eval_*）与 testpaths 配置
├── .env                    # 环境变量（不纳入版本控制）
├── .gitignore              # Git 忽略规则
├── README.md               # 项目文档
│
├── eval/                   # RAG 评测
│   ├── golden.yaml             # 主金标集（100 条，含 15% 超纲题）
│   ├── golden_food_law.yaml    # 食品安全法垂直领域集（25 条，20 可答/5 超纲）
│   ├── golden_holdout.yaml     # 留出集（10 条，禁止用于调参）
│   ├── corpus/                 # 评测语料（ai_intro/ml_basics/... 多篇 txt）
│   ├── corpus_food_law/        # 食品安全法语料
│   └── run_eval.py             # 评测脚本（Hit Rate@k、拒答率、Wilson 区间、阈值扫描）
│
├── scripts/                # 运维/诊断脚本
│   ├── probe_real.py       # 真实链路冒烟探针（不 mock，需网络与模型缓存）
│   ├── eval_once.py        # 一次性评测：临时目录建库跑 hit@k / 拒答率 / top-1 分布
│   ├── diag_failures.py    # 诊断 hit@3 失败用例原因
│   ├── diag_holdout.py     # 诊断留出集表现
│   ├── diag_rank.py        # 测量 gold 向量 rank / BM25 / RRF 融合预演
│   └── dl_reranker.py      # 本地 reranker 模型就绪校验
│
├── tests/                  # 自动化测试
│   ├── __init__.py
│   ├── conftest.py         # 全局 fixture（KB_DIR 隔离、engine、client、mock_llm）
│   ├── postman_collection.json
│   ├── cases/              # 按案例细分的测试
│   │   ├── test_chat.py            # 聊天接口（正常/空消息/缺字段）
│   │   ├── test_chat_context.py    # 多轮上下文记忆
│   │   ├── test_rag_context.py     # RAG 上下文回归（第 6 轮上下文失效，P0）
│   │   ├── test_rag_assembly.py    # RAG 组装（system 提示与检索块拼接）
│   │   ├── test_citations.py       # 引用解析/构建
│   │   ├── test_citation_diag.py   # 引用诊断（越界/未解析/圈码/全角）
│   │   ├── test_rerank.py          # 重排层（注入假分数）
│   │   ├── test_stream.py          # SSE 流式端点
│   │   ├── test_timing.py          # timing 字段
│   │   ├── test_turn_window.py     # 多轮窗口截断
│   │   ├── test_upload_fake.py     # 上传（mock 检索）
│   │   ├── test_upload_real.py     # 上传（真实向量库）
│   │   └── test_frontend.py        # 前端页面
│   └── test_files/             # 测试用样例文件（txt/pdf）
│
├── .github/workflows/ci.yml # CI 工作流（pytest smoke+regression、缓存 HF 模型）
└── jmeter/                  # JMeter 性能与接口测试
    ├── chatingAI.jmx        # JMeter 测试计划
    ├── test_data.csv        # CSV 参数化测试数据
    └── report               # 命令行生成的 HTML 测试报告
```

## 部署与运行

### 环境要求

- Python 3.8 或更高版本
- 有效的智谱 AI API 密钥
- 首次运行需联网下载嵌入模型 `bge-small-zh-v1.5`（约 100MB+）与重排模型 `bge-reranker-base`

### 安装步骤

1. 克隆代码仓库。
2. 创建虚拟环境并激活。
3. 安装依赖：

```bash
pip install -r requirements.txt
```

4. 下载模型到本地缓存：

```bash
# 嵌入模型由启动时自动从 hf-mirror 下载并缓存
# 重排模型：见 scripts/dl_reranker.py 对应的路径 E:\chatingAI\models\bge-reranker-base
```

5. 在项目根目录下创建 `.env` 文件，内容如下：

```
ZHIPU_API_KEY=your_api_key_here
```

6. 启动后端服务：

```bash
uvicorn backend:app --reload --port 8000
```

7. 使用浏览器打开 `frontend.html`，即可进行流式对话、上传文档测试。

## API 接口说明

### 1. 发送对话消息（非流式）

- **端点**：`POST /chat`
- **Content-Type**：`application/json`

**请求体：**

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| session_id | string | 是 | 会话标识符，用于区分不同对话 |
| message | string | 是 | 用户输入的消息（不能为空，为空返回 400） |

**响应体：**

| 字段 | 类型 | 描述 |
|------|------|------|
| reply | string | 模型生成的回复内容 |
| citations | array | 引用的来源（index/filename/chunk_no/score/snippet），无引用则为空数组 |
| citation_diag | dict | 引用解析诊断（out_of_range / unparsed / parse_fail_count） |
| timing | dict | 耗时（retrieve_ms / llm_ms / total_ms） |

**示例请求：**

```json
{ "session_id": "user_123", "message": "什么是RAG？" }
```

**示例响应：**

```json
{
  "reply": "RAG 是检索增强生成……[1]",
  "citations": [
    { "index": 1, "filename": "test_doc.txt", "chunk_no": 1, "score": 0.91, "snippet": "检索增强生成（RAG）……" }
  ],
  "citation_diag": { "parsed": 1, "out_of_range": [], "unparsed": [], "parse_fail_count": 0 },
  "timing": { "llm_ms": 1234, "total_ms": 1350 }
}
```

### 2. 发送对话消息（流式 SSE）

- **端点**：`POST /chat/stream`
- **Content-Type**：`application/json`；响应 `text/event-stream`
- 事件序列：`delta`（`{"text": "..."}` 逐段吐字）→ `done`（携带 `citations`/`timing`/`citation_diag`）或 `error`（`{"detail": "..."}`，异常时回滚当前 user 消息）。

### 3. 上传知识库文件（异步）

- **端点**：`POST /upload`
- **Content-Type**：`multipart/form-data`
- **请求参数**：`file`（.pdf 或 .txt；空文件返回 422，空文件名返回 400，不支持格式返回 400）
- **响应**：`202`，返回 `{task_id, status: "pending", filename, normalized_name, created_at}`

### 4. 查询上传任务进度

- **端点**：`GET /tasks/{task_id}`
- **响应**：`{task_id, status, filename, normalized_name, added, removed_old, error, ...}`；status ∈ `pending/parsing/chunking/embedding/ready/failed`；未知 task_id 返回 404。`added` / `removed_old` 仅 ready 时存在（入库新增/差集删除块数）。

### 5. 健康检查

- **端点**：`GET /health`
- **用途**：存活与就绪探测，返回 `{"status": "ok"}`（启动时在 lifespan 中初始化向量库）。

## 自动化测试

### 一、pytest 功能自动化测试

分层执行，默认只跑离线用例（`-m "not e2e"`）：

```bash
# 离线用例（默认 marker，无需 server）
python -m pytest -q

# 单跑冒烟 + 回归（CI 用）
python -m pytest -m "smoke or regression"

# 端到端（需要 server + 真实 key）
python -m pytest -m e2e

# 生成 HTML 报告
python -m pytest -q --html=report.html --self-contained-html

# 真实链路冒烟（不 mock，需网络与 HF 缓存）
python scripts/probe_real.py
```

**分层用例**：

| 分层 | 说明 |
|------|------|
| smoke | 冒烟，验证核心链路连通（快速） |
| regression | 回归，覆盖历史缺陷与核心行为 |
| e2e | 需要真实 server + 真实 LLM，不进 CI |
| eval_* | 评测侧选件（检索/生成），比例指标只输出趋势、不参与 gate |

### 二、RAG 评测（eval/）

```bash
# 单档评测（阈值取线上常量 SIMILARITY_THRESHOLD）
python eval/run_eval.py

# 显式阈值
python eval/run_eval.py --threshold 0.5

# 阈值网格扫描，输出 eval/threshold_sweep.md（选档规则：Wilson 下界相对最优降幅 ≤2pp 内最高阈值）
python eval/run_eval.py --sweep

# 自定义 k 与向量库目录
python eval/run_eval.py --k 5 --kb <dir>
```

> 比例指标（命中率/拒答率）在 100 样本下 Wilson 区间宽度大，不用于判定失败；门禁由确定性断言（gold 是否被召回）在 pytest 侧保证。评测脚本不返回失败码。

### 三、JMeter 接口与性能测试

测试计划位于 `jmeter/chatingAI.jmx`，覆盖接口冒烟、多轮对话、文件上传、CSV 数据驱动、并发压测场景。

```bash
jmeter -t jmeter/chatingAI.jmx                       # GUI 调试
jmeter -n -t jmeter/chatingAI.jmx -l result.jtl -e -o jmeter/report   # 命令行 + HTML 报告
```

### 四、测试发现的缺陷（历史）

测试过程发现并修复的多处缺陷：

1. **API 兼容性**：新版 `langchain-chroma` 移除 `persist()` 方法导致运行时异常。
2. **边界值**：空消息未做业务校验，新增非空校验返回 400。
3. **多轮上下文缺陷（P0）**：原 `sessions[...][-10:]` 截断会把首位的 system 消息挤出窗口且截断在不成对位置；改为「始终保留 system + 最近 5 轮成对问答」，以 `tests/cases/test_rag_context.py` 锁定。
4. **空块误删**：`store_chunks([], ...)` 若走差集删除会删掉同 source 全部旧块；已加空块短路返回 `(0, 0)`。

## 注意事项

- 多轮对话始终保留 system 消息，并保留**最近 5 轮**成对问答 + 当前问题；截断起点按 user 定位，保证窗口以 user 开头。
- 对话历史存储在内存中，服务重启后丢失。
- 上传文档持久化到 `chroma_db/`，重启后知识库仍有效。
- **更换嵌入模型或 hnsw 度量后必须删除旧的 `chroma_db/` 目录再重建**（`kb_manifest.json` 会校验模型/度量一致性，不匹配直接报错）。
- 向量库目录可用环境变量 `KB_DIR` 覆盖（测试隔离用）。
- 重排层可设 `RERANK_DISABLED=1` 关闭（CI/测试用，恒等截断、不加载模型）；生产默认加载 `bge-reranker-base`。
- **更换嵌入模型前删除 `chroma_db/` 再重建**（否则向量维度/度量不匹配直接报错）。
- 启动后 Swagger 文档地址：`/docs`（如 http://127.0.0.1:8000/docs）。
- 访问 huggingface 受限时，项目已设置 `HF_ENDPOINT=https://hf-mirror.com` 走镜像下载。
- `v0.3-citation` 为不完整快照（仅提交前端、引用后端代码未提交），**不可用于回滚**；含引用溯源功能的第一个可运行快照是 `v0.4-rerank`。

## 后续扩展方向

- 增加用户认证与权限管理
- 增加工具调用（Function Calling）
- 部署至云服务器提供在线演示服务
- 集成 CI/CD，实现 pytest + JMeter 测试自动化执行

## 许可证

本项目遵循 MIT 许可证。

# 效果展示

![对话示例](screenshot.png)

## 测试报告

![Postman测试报告](Postman_report.png)

![JMeter 性能测试报告](jmeter_report.png)
