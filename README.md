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

| 组件      | 技术选型                                           |
|---------|------------------------------------------------|
| 后端框架    | FastAPI                                        |
| Web 服务器 | Uvicorn                                        |
| 大模型 API | 智谱 AI（glm-4-flash）                             |
| 向量数据库   | Chroma（langchain-chroma，cosine 度量）             |
| 文本嵌入模型  | BAAI/bge-small-zh-v1.5（512 维，CPU，归一化嵌入）        |
| 重排模型    | BAAI/bge-reranker-base（CrossEncoder，CPU）       |
| 文本切分    | langchain-text-splitters（chunk=350，overlap=50） |
| PDF 解析  | pypdf                                          |
| 功能自动化测试 | pytest + TestClient + pytest-html              |
| 性能/接口测试 | Apache JMeter                                  |
| 接口调试    | Postman                                        |
| 环境变量    | python-dotenv                                  |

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
│   ├── jmeter/                  # JMeter 性能与接口测试
│   │   └── jmeter_report.png        # JMeter 测试报告
│   ├── postman/                  # Postman 接口测试
│   │   ├── postman_collection.json        # Postman 测试计划
│   │   └── Postman_report.png        # Postman 测试报告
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
│   └── report.html             # 命令行生成的 HTML 测试报告
└── .github/workflows/ci.yml # CI 工作流（pytest smoke+regression、缓存 HF 模型）

    
```

## 部署与运行

### 环境要求

- Python 3.8 或更高版本
- 有效的智谱 AI API 密钥
- 首次运行需联网自动拉取 embedding 模型 `BAAI/bge-small-zh-v1.5`（约 95MB）；reranker 模型 `BAAI/bge-reranker-base`（约 1.1GB）需手动准备，见下方「准备模型」

### 安装步骤

1. 克隆代码仓库。
2. 创建虚拟环境并激活。
3. 安装依赖：

```bash
pip install -r requirements.txt
```

### 准备模型

启动时会预热 embedding 与 reranker（各约 1–3 秒），因此服务从启动到可用比之前慢约 5 秒；`/health` 能返回即表示预热完成。

本项目用到两个模型，来源和准备方式不同：

1. **embedding 模型：`BAAI/bge-small-zh-v1.5`（约 95MB）**
   由 sentence-transformers 在服务首次启动时自动从 HuggingFace 拉取（脚本已设
   `HF_ENDPOINT=https://hf-mirror.com` 走镜像），无需手动下载。

2. **reranker 模型：`BAAI/bge-reranker-base`（ModelScope 途径实际下载约 3.1GB）**
   必须手动准备。体积口径：ModelScope 会下到 `model.safetensors` 与
   `pytorch_model.bin` 两份等价权重，外加 `onnx/` 目录（ModelScope 附带）；
   加载只用到 `model.safetensors`。onnx/ 与 pytorch_model.bin 均非加载必需，可按需删除。
   加载时按以下顺序取目录：
   - 先看环境变量 `RERANK_MODEL_DIR`，设了就用它的值；
   - 没设则用项目根下 `models/bge-reranker-base`。
   （即：你想放到哪都行——`models/` 下是默认位，或用 `RERANK_MODEL_DIR` 指到别处。）

   `models/` 已被 `.gitignore` 排除，clone 下来是空的。先把模型下到默认位置
   `models/bge-reranker-base`（或下到别处后用 `RERANK_MODEL_DIR` 指过去）。
   两种下载途径，首选 ModelScope：

   - **ModelScope（首选，国内直连、支持断点续传）**：`modelscope` 命令不在
     `requirements.txt` 里，需先 `pip install modelscope`，再：

     ```bash
     modelscope download BAAI/bge-reranker-base --local-dir models/bge-reranker-base
     ```

     注：ModelScope 该仓库会附带 `onnx/` 和 `configuration.json`（ModelScope 特有），
     属正常现象，可忽略，不影响加载。

   - **HuggingFace（备选）**：`hf` 命令已随依赖提供，但必须先设镜像，否则连不上。
     在本 shell 里先设 `HF_ENDPOINT` 再下载：

     ```powershell
     $env:HF_ENDPOINT = "https://hf-mirror.com"
     hf download BAAI/bge-reranker-base --local-dir models/bge-reranker-base
     ```

     （`hf` 来自 `huggingface_hub`，由 `sentence-transformers` 一并装入，无需额外安装；
     旧命令 `huggingface-cli` 已废弃不可用，别用它。先设 `HF_ENDPOINT` 的原因是：代码里设的
     镜像只对服务进程生效，`hf` 是独立进程看不到它；不设会直连 huggingface.co 并失败
     （实测 SSL 证书校验失败）。）

   下完可用 `python scripts/dl_reranker.py` 校验本地文件是否齐备
   （它检查 config / tokenizer / sentencepiece / model.safetensors 五个必需文件，
   缺失会报错退出并列出缺项）。注意该脚本只做就绪校验，不负责下载。

   已知限制：校验脚本要求存在 `model.safetensors`，目前只在 ModelScope 副本上确认过；
   若走 HuggingFace 途径后校验提示缺该文件，说明该镜像未提供 safetensors 版权重，
   此时目录里有 `pytorch_model.bin` 即可离线加载（CrossEncoder 两者都认），
   或直接改用 ModelScope 途径。

3. **想先跳过重排（省掉这次下载）**：
   设 `RERANK_DISABLED=1` 再启动。此时重排退化为恒等（原序截断取 top-k），
   检索质量会降到 hit@3 16/20——只是省资源的过渡，并非完整效果。

4. 在项目根目录下创建 `.env` 文件，内容如下：

```
ZHIPU_API_KEY=your_api_key_here
```

5. 启动后端服务：

```bash
uvicorn backend:app --reload --port 8000
```

6. 使用浏览器打开 `frontend.html`，即可进行流式对话、上传文档测试。

### 配置

- **LLM**：使用智谱 AI 的 `glm-4-flash` 模型，需要 API Key，写在项目根目录的 `.env` 里：

  ```
  ZHIPU_API_KEY=your_api_key_here
  ```

  （变量名以 `backend.py` 为准；启动时未读到会直接报错退出。）
- **端口**：固定 `8000`。`frontend.html` 里请求地址是硬编码的
  `http://localhost:8000/...`，若改端口，`frontend.html` 与启动命令要一起改。

## API 接口说明

### 1. 发送对话消息（非流式）

- **端点**：`POST /chat`
- **Content-Type**：`application/json`

**请求体：**

| 字段         | 类型     | 必填 | 描述                     |
|------------|--------|----|------------------------|
| session_id | string | 是  | 会话标识符，用于区分不同对话         |
| message    | string | 是  | 用户输入的消息（不能为空，为空返回 400） |

**响应体：**

| 字段            | 类型     | 描述                                                    |
|---------------|--------|-------------------------------------------------------|
| reply         | string | 模型生成的回复内容                                             |
| citations     | array  | 引用的来源（index/filename/chunk_no/score/snippet），无引用则为空数组 |
| citation_diag | dict   | 引用解析诊断（out_of_range / unparsed / parse_fail_count）    |
| timing        | dict   | 耗时（retrieve_ms / llm_ms / total_ms）                   |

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

### 接口变更记录

- `/chat` 与 `/chat/stream` 的响应字段 `sources` → `citations`（旧字段 `sources` 已不再返回）。
  新字段 `citations` 为数组，每项含 `index`（回答中引用编号，1-based）、`filename`（来源文件规范名，
  即 `normalized_name`）、`chunk_no`（块号）、`score`（相似度，保留 4 位小数）、`snippet`（块内容前 120 字符）。
  旧字段 `sources` 为来源路径数组，不含上述结构。客户端如需引用溯源，应改用 `citations`。
- `refused`（布尔，`/chat` 与 `/chat/stream` 都有）：true 表示本轮被可答性判定拒绝，此时 `citations` 为空、正文为固定话术。
- `reply`（字符串，仅 `/chat/stream` 的 `done` 帧、仅拒答时出现）：与 `/chat` 拒答时的 `reply` 同源同值，前端据此渲染正文。
- `timing.judge_ms`（数字，判定执行时才有）：可答性判定耗时。`REFUSAL_DISABLED=1` 时该字段不存在，其余字段与接入前一致。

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

| 分层         | 说明                              |
|------------|---------------------------------|
| smoke      | 冒烟，验证核心链路连通（快速）                 |
| regression | 回归，覆盖历史缺陷与核心行为                  |
| e2e        | 需要真实 server + 真实 LLM，不进 CI      |
| eval_*     | 评测侧选件（检索/生成），比例指标只输出趋势、不参与 gate |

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

#### 评测结果

- **开发集（20 条可答 + 5 条 OOS，共 25 条）**：重排前 hit@3 16/20；上线 bge-reranker-base 后 hit@3 20/20；
  hit@1 前后均为 14/20。
- **留出集（10 条，未参与调参）**：hit@3 9/10，hit@1 8/10。
- **唯一失败用例**：gold 在向量检索引擎里排第 4（向量 rank 4/50，分 0.7034），
  reranker 见过它但没有抬进 top3。已知机制上限：cross-encoder 判的是「这段是否在
  回答你」，判不了「它是不是规则本体」，这类问题调参解决不了。
- **已知边界**：
  - 留出集 10 条（含答错那条）rerank 分均 ≥0.9799，分数对答对/答错没有区分度； 
  - 开发集上 answerable 侧最低 0.4015，OOS 侧最高 0.9855，两段区间重叠 [0.4015, 0.9855]。 
  - 当前未实现拒答；生成前判定已离线验证可行，尚未接入，见下节。
  - 难例集未继续扩展：现有负样本 50 条（30 条近/远域 + 20 条难负）已足以支撑「分数阈值不可行」这个结论——同一批数据下阈值路线漏 11/50，生成层漏 1/50。继续扩样本对结论是边际收益递减，且要避免对判定提示词过拟合就需要第三批独立验证集，故本阶段不做。
  - 多轮 query rewrite 未做：属于新增功能，落地后检索、引用、拒答三条链路都要重新验证，不改变现有的能力边界，故推迟。
  - 未做从零 clone 验证：README 的步骤是按开发机环境写的，没有在干净机器上从零走通过。已知风险集中在「准备模型」一节——`models/` 在 `.gitignore` 内，clone 后为空，reranker 需手动放入或指定 `RERANK_MODEL_DIR`；不准备时设 `RERANK_DISABLED=1` 可以跑通，但 hit@3 从 20/20 降到 16/20。

#### 拒答为什么不走分数阈值

- **结论**：拒答不能靠检索分数阈值实现。向量 top1 只能当廉价预筛，而且它筛掉的是「用词不像」
  而不是「答不了」——用词近但语义不归本法管的问题，向量 top1 依然很高。
- **数据规模**：30 条近/远域负样本（逐条核对召回块，均答不了）+ 20 条 905 型难负样本
  （只审过问法，未逐条核对召回块）+ 20 条可答正样本。
- **四个特征各自的不可分证据**（各特征的正负区间互相重叠，任一单独设阈值都会误伤一侧）：
  - 向量 top1 正 0.642–0.847，负 0.408–0.715；零误拒阈值 0.6418 下，20 条难负样本漏 9 条。
  - rerank top1 正 0.402–0.999，负 0.003–0.867；
  - rerank gap 正 0.000–0.802，负 0–0.438；
  - 过滤后块数 正 12 或 30，负 0–30。
- **两条对照样本**，说明上面的机制：
  - 「食品经营许可证网上申报系统账号密码忘了找谁重置」向量 top1 0.6754，**漏放**——用词全在
    法条语域内，阈值拦不住；
  - 「十倍赔偿的赔款要交个税吗」向量 top1 0.5442，**拦住**——但这只是因为它用词偏到
    财务领域，不是因为它「确实答不了」。

- **生成前判定**：在检索之后、生成之前插一次判定调用。模型只输出结构化标签
  （能答/不能答/拿不准 + 支持条号 + 理由），拒不拒由后端按标签分支决定。判定输入与
  生成器看到的一致（同一个 search_relevant_chunks，k=3），且不给向量分/rerank 分——
  给了分数它就会退回「像不像」的判断。
- **实测数字**：20 条可答正样本全部通过（误拒 0）；50 条负样本拦住 49 条、漏放 1 条。
  其中 10 条是「检索返回空列表」直接拒，不花模型调用。另有 2 条正样本，模型把法条
  条号填进了「块号」字段，后端按 reason 里的「第X条」反查候选块后纠正，判定本身是对的。
- **与阈值路线的对比**：同样这 50 条负样本，向量 top1 在零误拒阈值 0.6418 下漏 11 条，
  生成前判定漏 1 条。
- **判定器的剩余误差**：在「字面高度相似但适用前提不同」时会误判。例：「餐厅服务员
  打翻汤烫到顾客赔多少」被判为能答，引用第一百四十八条「赔偿损失」；但该条前提是
  「食品不符合食品安全标准」，服务过失不适用该条。这类判断需要核对条文前提与事实
  是否同构，当前模型做不到，50 条负样本中漏放 1 条。
- **状态与代价**：判定已接入服务（`backend.py` 的 `_judge_refusal`），线上行为见下节。代价是多一次 LLM 调用：稳态下一次可答提问约 16.9 秒，其中重排 6.2 秒、判定 2.5 秒、生成 7.1 秒。设 `REFUSAL_DISABLED=1` 可完全回退到接入前行为（不加 `judge_ms`，其余字段逐字段一致）。
- **已知短板**
  - **前端渲染层没有行为测试**：`tests/cases/test_frontend.py` 全是 HTML 字符串匹配（`assert "xxx" in html`），只能防代码被删，防不住逻辑错误。本项目出现过两种：done 兜底条件永不成立（判空条件撞上永远是 `"AI:"` 的气泡内容）、拼接丢空格（`innerText` 读时规范化行尾空白）。两次都是离线全绿、靠人工截图才发现。渲染结果目前靠人工验收。
  - **判定器的漏放会在线上真实发生**：离线 50 条负样本漏放 1 条（`id=903`「餐厅服务员打翻汤烫到顾客赔多少」，模型引第 148 条「赔偿损失」判能答，但该条前提是「食品不符合食品安全标准」，不适用服务过失）。接入后这条不再是纸面误差，线上会真的答一个依据不成立的问题。不再为单条样本调提示词——过拟合风险，且没有第三批验证集可用。

#### 线上拒答怎么走

判定按三层短路，前两层不花模型调用：

| 顺序 | 条件                               | 动作       | 代价                            |
|----|----------------------------------|----------|-------------------------------|
| 1  | 检索返回空                            | 直接拒      | 0 次 LLM                       |
| 2  | 检索非空 → GLM-4-Flash 判「这些条文能否直接回答」 | 拒 / 放行   | 1 次 LLM（temperature=0，约 2.5s） |
| 3  | 判定链路异常（超时 / 非 200 / JSON 解析失败）   | 放行 + 打日志 | 0                             |

放行的档位是 `能答` 与 `能答-按条号映射`（模型把法条条号写进 `blocks` 字段时，用 `_clause_map` 反查回块号）。拒答时正文固定为「根据现有资料，无法回答该问题。」，`citations` 为空、`refused=true`，前端不再渲染「未引用知识库」卡片。

失败策略是 **fail-open**：判定链路不可用时优先保证服务可用——宁可漏放，也不让整条问答链因判定超时而不可用。

#### 单次可答提问的耗时归因：
**（CPU 单机，`RERANK_CANDIDATES=30`，同一问题多次运行的稳态）**

| 段                          | 典型    | 区间         |
|----------------------------|-------|------------|
| 检索（query embedding + 向量查询） | 0.02s | 0.01–0.18s |
| 重排（30 候选一次前向，batch=32）     | 6.2s  | 6.0–8.3s   |
| 可答性判定（GLM-4-Flash）         | 2.5s  | 2.1–3.6s   |
| 生成（首字约 1.0s）               | 7.1s  | 4.6–11.4s  |
| 合计                         | 16.9s | 13.7–19.8s |

四段之和恒等于 `total_ms`，这一点由测试锁定，不是估的。各段波动约 ±20%：重排受本机 CPU 负载影响，生成受 GLM 网络往返影响。
**冷启动与预热**：embedding 与 reranker 都是延迟加载。未预热时第一个请求额外承担 embedding 约 1.2 秒、reranker 约 3.0 秒，单次 `total` 可到 22 秒。现已在 `init_vector_store` 成功路径末尾触发两次预热（best-effort，失败只打日志不抛异常），代价是服务启动慢约 5 秒，稳态请求不再承担。
**重排为什么不能靠 batch 优化**：实测逐条 predict 280ms/对，一次传 30 对（batch=32）327ms/对，批量反而慢 17%。原因是批内 padding 到最长序列——30 条候选长度差异大，短块被补齐，算力花在 padding 上。所以批次调优是死路；要真正压下来只能截断输入（`max_length`）或减少候选（`RERANK_CANDIDATES`），两者都会改变 hit@3，属于必须重跑全部评测集的改动，本阶段不做。
**结论**：用户等待的时间里，模型生成约占四成，重排与判定合计占一半以上——瓶颈在「先判断这句能不能答」，不在生成。

### 三、JMeter 接口与性能测试

测试报告位于 `tests/jmeter/jmeter_report.png`，覆盖接口冒烟、多轮对话、文件上传、CSV 数据驱动、并发压测场景。

### 四、测试发现的缺陷

测试过程发现并修复的多处缺陷：

1. **API 兼容性**：新版 `langchain-chroma` 移除 `persist()` 方法导致运行时异常。
2. **边界值**：空消息未做业务校验，新增非空校验返回 400。
3. **多轮上下文缺陷（P0）**：原 `sessions[...][-10:]` 截断会把首位的 system 消息挤出窗口且截断在不成对位置；改为「始终保留 system + 最近 5 轮成对问答」，以 `tests/cases/test_rag_context.py` 锁定。
4. **空块误删**：`store_chunks([], ...)` 若走差集删除会删掉同 source 全部旧块；已加空块短路返回 `(0, 0)`。
5. **引用越界**：引用区间跨度超过 50 时整段引用被丢弃；加 `_RANGE_SPAN_CAP = 50` 上限，越界编号进 `out_of_range`，其余照常返回。
6. **计时口径**：`llm_ms` 与 `total_ms` 写的是同一个表达式，把检索、重排、判定约 9 秒也算进 LLM（实测 14675ms 里 LLM 仅 4555ms）；改为独立锚点，并以「慢检索下 `total_ms - llm_ms >= 100`」锁定。
7. **检索层静默返回空**：`search_relevant_chunks` 在 `_store is None` 时 `return []`，与「库里没内容」不可区分；改为抛 `VectorStoreNotReady`，以 `tests/cases/test_store_not_init.py` 锁定（红证 `DID NOT RAISE`）。
8. **拒答正文空白**：`/chat/stream` 拒答只发一个不带正文的 `done` 帧，前端正文只认 `delta`；done 帧补 `reply`，前端以 `receivedDelta` 判据兜底。
9. **前端兜底判据失效**：气泡初始内容是 `"AI: "`，`innerText` 读取时规范化行尾空白，`innerText.trim() === ""` 永不成立；拼接改用 `textContent`，配套 `white-space: pre-wrap`。
10. **CI 门禁失效**：`pytest -m "smoke or regression"` 覆盖了 `pytest.ini` 里的 `-m "not e2e"`，105 条只跑 21 条；改为全量 `pytest -v --tb=short`，删掉 nightly job。
11. **依赖缺失**：`requirements.txt` 漏 `python-multipart` 等，CI 首次真跑即 `RuntimeError`；已补齐。
12. **重排模型路径硬编码**：`dirname(dirname(abspath(__file__)))` 多算一层，测试沿用同一错误公式所以一起绿；改为锚点法（从 `rerank.py` 逐级向上，第一个含 `backend.py` 的目录即项目根）。
13. **孤立 assistant 打头**：窗口起点算错，首条对话消息变成被污染的 assistant；`_start_of_last_user_window` 改为数够取该 user 的索引。
14. **报告与代码不符**：有一次报告称已修日志截断，代码实际未改；补 `capsys` 三条断言后首跑即红。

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

![Postman测试报告](tests/postman/Postman_report.png)

![JMeter 性能测试报告](tests/jmeter/jmeter_report.png)
