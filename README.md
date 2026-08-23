# AI 知识库问答机器人 chatingAI

## 项目概述

本项目实现了一个基于大语言模型 API + 检索增强生成（RAG）的智能问答机器人后端服务，支持多轮对话上下文记忆和自定义知识库上传。前端提供简单的 Web 交互界面，系统采用 FastAPI 框架构建，通过环境变量管理 API 密钥。

## 核心功能

- **多轮对话记忆**：基于会话 ID 维护独立对话历史，支持上下文连贯性，默认保留最近 10 轮对话。
- **知识库问答（RAG）**：支持上传 PDF/TXT 文件构建向量知识库，回答问题时自动检索相关文档片段作为参考。
- **RESTful API**：提供 `/chat`（对话）和 `/upload`（文件上传）两个核心接口。
- **前端交互**：HTML/JS 实现的聊天界面，支持实时消息收发。
- **配置管理**：使用 `.env` 文件存储 API 密钥，避免硬编码。
- **接口自动化测试**：基于 pytest + Postman 搭建完整的接口测试体系，覆盖正常流、异常流、边界值场景。

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| 后端框架 | FastAPI |
| Web 服务器 | Uvicorn |
| 大模型 API | 智谱 AI (GLM-4-Flash) |
| 向量数据库 | Chroma（langchain-chroma） |
| 文本嵌入模型 | sentence-transformers（paraphrase-multilingual-MiniLM-L12-v2） |
| 文本切分 | langchain-text-splitters |
| PDF 解析 | pypdf |
| 自动化测试 | pytest + Requests + pytest-html |
| 接口调试 | Postman |
| 环境变量 | python-dotenv |

## 目录结构

```
chatingAI/
├── backend.py              # FastAPI 应用主逻辑（接口定义、LLM 调用）
├── vector_store.py         # 向量库初始化、文档添加、相似度检索
├── frontend.html           # 前端聊天页面
├── requirements.txt        # Python 依赖列表
├── test_doc.txt            # 测试用样例文件
├── .env                    # 环境变量（不纳入版本控制）
├── .gitignore              # Git 忽略规则
├── README.md               # 项目文档
└── tests/                  # 自动化测试
    ├── __init__.py
    ├── conftest.py         # 全局 fixture（base_url、unique_session_id）
    ├── test_chat.py        # 聊天接口测试用例
    └── test_upload.py      # 文件上传接口测试用例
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

> **注意**：国内网络环境下，若 HuggingFace 模型下载超时，可在 `backend.py` 顶部添加 `os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"` 使用国内镜像。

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

**示例请求：**

```json
{
  "session_id": "user_123",
  "message": "你好，请介绍一下自己"
}
```

**示例响应：**

```json
{
  "reply": "你好，我是AI助手，很高兴为你服务。"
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

## 自动化测试

### 测试框架

- **pytest + Requests**：接口自动化测试，支持 fixture、参数化、HTML 报告
- **Postman**：接口调试与集合批量测试

### 运行测试

确保后端服务已启动，然后执行：

```bash
# 运行所有测试
pytest tests/ -v

# 生成 HTML 测试报告
pytest tests/ -v --html=report.html --self-contained-html
```

### 测试覆盖

| 测试模块 | 用例数 | 覆盖场景 |
|----------|--------|----------|
| test_chat.py | 5+ | 正常对话、多轮上下文、缺字段（参数化）、空消息校验 |
| test_upload.py | 2+ | 正常上传 txt、不支持格式拒绝 |

### 测试发现的缺陷

测试过程中发现并修复了 3 个接口缺陷：

1. **变量拼写错误**：上传接口中 `temp_path` 误写为 `temyp_path`，导致 500 错误
2. **API 兼容性问题**：向量库调用新版 langchain-chroma 已移除的 `persist()` 方法，导致运行时异常
3. **边界值缺陷**：空消息未做业务校验，通过 FastAPI 参数校验后调用 AI 接口报错返回 500，新增非空校验返回 400

## 注意事项

- 请勿将 `.env` 文件提交至版本控制系统，以防止 API 密钥泄露。
- 默认保留最近 10 轮对话历史作为上下文，避免超出模型 token 限制。
- 对话历史存储在内存中，服务重启后会丢失。
- 上传的文档会持久化到 `chroma_db/` 目录，重启后知识库仍然有效。
- 若更换 API 提供商，需相应修改 `backend.py` 中的 URL 和请求格式。

## 后续扩展方向

- 增加用户认证与权限管理
- 增加工具调用（Function Calling）功能，实现天气查询、计算等操作
- 支持流式响应（SSE），提升对话体验
- 部署至云服务器提供在线演示服务
- 集成 CI/CD，实现测试自动化执行

## 许可证

本项目遵循 MIT 许可证。
