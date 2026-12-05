# AI 知识库问答机器人 chatingAI

## 项目概述

本项目实现了一个基于大语言模型 API + 检索增强生成（RAG）的智能问答机器人后端服务，支持多轮对话上下文记忆和自定义知识库上传。前端提供简单的 Web 交互界面，系统采用 FastAPI 框架构建，通过环境变量管理 API 密钥。

## 核心功能

- **多轮对话记忆**：基于会话 ID 维护独立对话历史，支持上下文连贯性，始终保留 system 消息并保留最近 5 轮成对问答。
- **知识库问答（RAG）**：支持上传 PDF/TXT 文件构建向量知识库，回答问题时自动检索相关文档片段作为参考。
- **RESTful API**：提供 `/chat`（对话）和 `/upload`（文件上传）两个核心接口。
- **前端交互**：HTML/JS 实现的聊天界面，支持实时消息收发。
- **配置管理**：使用 `.env` 文件存储 API 密钥，避免硬编码。
- **接口自动化测试**：基于 pytest + Postman +JMeter 搭建完整的接口功能与性能测试体系，覆盖正常流、异常流、多轮对话、参数化、并发压测场景。

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| 后端框架 | FastAPI |
| Web 服务器 | Uvicorn |
| 大模型 API | 智谱 AI (GLM-4-Flash) |
| 向量数据库 | Chroma（langchain-chroma） |
| 文本嵌入模型 | BAAI/bge-small-zh-v1.5（512 token，cosine 度量） |
| 文本切分 | langchain-text-splitters |
| PDF 解析 | pypdf |
| 功能自动化测试 | pytest + Requests + pytest-html |
| 性能/接口测试 | Apache JMeter（CSV 参数化、并发压测、HTML 报告） |
| 接口调试 | Postman |
| 环境变量 | python-dotenv |

## 目录结构

```
chatingAI/
├── backend.py              # FastAPI 应用主逻辑（接口定义、LLM 调用、会话截断）
├── vector_store.py         # 向量库初始化、文档添加、相似度检索
├── frontend.html           # 前端聊天页面
├── requirements.txt        # Python 依赖列表
├── .env                    # 环境变量（不纳入版本控制）
├── .gitignore              # Git 忽略规则
├── pytest.ini              # 测试 marker（smoke/regression/eval）与 testpaths 配置
├── README.md               # 项目文档
├── eval/                    # RAG 评测
│   ├── golden.yaml          # 金标集（100 条，含 15% 超纲题）
│   └── run_eval.py          # 评测脚本（Hit Rate@3、拒答率、Wilson 置信区间）
├── tests/                  # 自动化测试
│   ├── __init__.py
│   ├── conftest.py         # 全局 fixture（base_url、unique_session_id、KB_DIR 隔离、mock_llm）
│   ├── test_chat.py        # 聊天接口测试用例
│   ├── test_upload.py      # 文件上传接口测试用例
│   ├── cases/
│   │   └── test_rag_context.py  # RAG 上下文回归用例（第 6 轮上下文失效，P0）
│   └── test_files/         # 测试用样例文件
├── .github/workflows/      # CI 工作流（pytest smoke+regression、缓存 HF 模型）
└── jmeter/                 # JMeter 性能与接口测试
    ├── chatingAI.jmx       # JMeter 测试计划（线程组、取样器、断言、监听器）
    ├── test_data.csv       # CSV 参数化测试数据（多用户模拟）
    └── report              # 命令行生成的 HTML 测试报告
```

## 部署与运行

### 环境要求

- Python 3.8 或更高版本
- 有效的智谱 AI API 密钥
- 首次运行需联网下载嵌入模型（约 100MB+）

### 安装步骤

1. 克隆代码仓库。
2. 创建虚拟环境并激活。
3. 安装依赖：

```bash
pip install -r requirements.txt
```

4. 在项目根目录下创建 `.env` 文件，内容如下：

```
ZHIPU_API_KEY=your_api_key_here
```

5. 启动后端服务：

```bash
uvicorn backend:app --reload --port 8000
```

6. 使用浏览器打开 `frontend.html` 文件，即可进行对话测试。


## API 接口说明

### 1. 发送对话消息

- **端点**：`POST /chat`
- **Content-Type**：`application/json`

**请求体：**

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| session_id | string | 是 | 会话标识符，用于区分不同对话 |
| message | string | 是 | 用户输入的消息（不能为空） |

**响应体：**

| 字段 | 类型 | 描述 |
|------|------|------|
| reply | string | 模型生成的回复内容 |
| sources | array | 检索命中的参考来源（source + score），无命中时为空数组 |

**示例请求：**

```json
{
  "session_id": "user_123",
  "message": "什么是RAG？"
}
```

**示例响应：**

```json
{
  "reply": "RAG是检索增强生成……",
  "sources": [
    { "source": "test_doc.txt", "score": 0.91 }
  ]
}
```

### 2. 上传知识库文件

- **端点**：`POST /upload`
- **Content-Type**：`multipart/form-data`

**请求参数：**

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| file | file | 是 | 上传的文件，仅支持 .pdf 或 .txt 格式 |

**响应体：**

| 字段 | 类型 | 描述 |
|------|------|------|
| message | string | 上传结果提示，包含添加的文本块数量 |

**示例响应：**

```json
{
  "message": "成功添加 5 个文本块"
}
```

### 3. 健康检查

- **端点**：`GET /health`
- **用途**：存活与就绪探测（负载均衡/监控），返回 `{"status": "ok"}`。

## 自动化测试

### 一、pytest 功能自动化测试

- **pytest + Requests**：接口自动化测试，支持 fixture、参数化、HTML 报告
- **Postman**：接口调试与集合批量测试

```bash
pytest -q            # 15 条离线用例，不需要 server
uvicorn backend:app  # 另开终端启动服务
pytest -m e2e        # 5 条端到端，需要 server 和真实 key
python scripts/probe_real.py  # 真实链路冒烟，不 mock，需网络与 HF 缓存
```


确保后端服务已启动，然后执行：

```bash
# 运行所有测试
pytest tests/ -v

# 生成 HTML 测试报告
pytest tests/ -v --html=report.html --self-contained-html
```

**测试覆盖**

| 测试模块 | 用例数 | 覆盖场景 |
|----------|--------|----------|
| test_chat.py | 5+ | 正常对话、多轮上下文、缺字段（参数化）、空消息校验 |
| test_upload.py | 2+ | 正常上传 txt、不支持格式拒绝 |

### 二、JMeter 接口与性能测试

使用 Apache JMeter 对核心接口进行功能验证与并发压测，测试计划位于 `jmeter/chatingAI.jmx`。

**测试场景：**

| 场景 | 说明 |
|------|------|
| 接口冒烟测试 | 验证 `/chat` 主路径连通性，JSON 断言校验 `reply` 字段 |
| 多轮对话测试 | 同一 `session_id` 连续发送多条消息，断言上下文记忆生效 |
| 文件上传测试 | `/upload`  multipart/form-data 上传 txt，断言返回"成功添加" |
| 数据驱动测试 | CSV Data Set Config 读取多组用户数据，模拟多用户场景 |
| 并发压测 | 5 并发用户 × 2 循环，聚合报告分析性能指标 |

**运行方式：**
```bash
# GUI 模式（调试脚本用）
jmeter -t jmeter/chatingAI.jmx

# 命令行非 GUI 模式（正式执行 + 生成 HTML 报告）
jmeter -n -t jmeter/chatingAI.jmx -l result.jtl -e -o jmeter/report
```
报告生成后打开 `jmeter/report/index.html` 查看可视化 Dashboard。

**性能测试结果（本地 5 并发）：**

| 指标 | 值 | 说明 |
|------|-----|------|
| 总请求数 | 10 | 5 线程 × 2 循环 |
| 错误率 | 0.00% | 全部请求成功 |
| P50（中位数） | 2884 ms | 典型用户响应时间 |
| P90 | 5550 ms | 90% 请求在 5.55s 内完成 |
| P99 | 10137 ms | 最差 1% 用户体验 |
| 吞吐量 | 40.7 /min | 约 0.68 请求/秒 |

> **瓶颈分析**：响应时间主要消耗在外部智谱 AI 大模型 API 的生成调用上，非 FastAPI 后端处理瓶颈。提升吞吐量需从模型选型或异步并发架构入手。
### 测试发现的缺陷

测试过程中发现并修复了 3 个接口缺陷：

1. **API 兼容性问题**：向量库调用新版 langchain-chroma 已移除的 `persist()` 方法，导致运行时异常
2. **边界值缺陷**：空消息未做业务校验，通过 FastAPI 参数校验后调用 AI 接口报错返回 500，新增非空校验返回 400
3. **多轮上下文缺陷（P0）**：原实现按 `sessions[session_id][-10:]` 直接截断历史，第 6 轮起会把排首位的 system 消息挤出窗口，导致模型失去检索参考与「不得编造」约束，且截断在不成对位置引起结构错乱。已改为「始终保留 system + 最近 5 轮成对问答 + 当前问题」，并以回归用例 `tests/cases/test_rag_context.py` 锁定

## 注意事项

- 多轮对话始终保留 system 消息，并在其基础上保留**最近 5 轮**成对问答 + 当前问题，避免超出模型 token 限制，也防止 system 约束被挤出窗口。
- 对话历史存储在内存中，服务重启后会丢失。
- 上传的文档会持久化到 `chroma_db/` 目录，重启后知识库仍然有效。
- **更换嵌入模型后必须删除旧的 `chroma_db/` 目录再重建**（否则向量维度不匹配会直接报错）。
- 若更换 API 提供商，需相应修改 `backend.py` 中的 URL 和请求格式。
- 启动服务后，Swagger 交互式 API 文档地址为 **`/docs`**（如 http://127.0.0.1:8000/docs）。
- **已知限制**：`eval/run_eval.py` 当前无法运行——`golden.yaml` 中部分样本缺 `keywords` 字段，`evaluate` 遍历时 `KeyError`。判定方式需改为基于 `gold_span`，待 A 阶段处理。
- `v0.3-citation` 为不完整快照（仅提交前端、后端引用代码未提交），**不可用于回滚**；含引用溯源功能的第一个可运行快照是 `v0.4-rerank`。

## 后续扩展方向

- 增加用户认证与权限管理
- 增加工具调用（Function Calling）功能，实现天气查询、计算等操作
- 支持流式响应（SSE），提升对话体验
- 部署至云服务器提供在线演示服务
- 集成 CI/CD，实现 pytest + JMeter 测试自动化执行

## 许可证

本项目遵循 MIT 许可证。

# 效果展示
![对话示例](screenshot.png)

## 测试报告

![Postman测试报告](postman_report.png)

![JMeter 性能测试报告](jmeter_report.png)