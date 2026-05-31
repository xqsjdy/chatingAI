
# 对话记忆聊天机器人chatingAI

## 项目概述

本项目实现了一个基于大语言模型 API 的聊天机器人后端服务，支持多轮对话的上下文记忆。前端提供一个简单的 Web 界面用于交互演示。系统采用 FastAPI 框架构建，通过环境变量管理 API 密钥，确保安全性。

## 核心功能

- 多轮对话记忆：基于会话 ID 维护独立对话历史，支持上下文连贯性。
- RESTful API：提供 `/chat` 端点，接收用户消息并返回模型回复。
- 前端交互：HTML/JS 实现的聊天界面，支持实时消息收发。
- 配置管理：使用 `.env` 文件存储 API 密钥，避免硬编码。

## 技术架构

| 组件 | 技术选型 |
|------|----------|
| 后端框架 | FastAPI |
| Web 服务器 | Uvicorn |
| 大模型 API | 智谱 AI (GLM-4-Flash) / 兼容 OpenAI 格式的 API |
| 依赖管理 | Python 3.8+ + pip |
| 环境变量 | python-dotenv |

## 目录结构

```

backend.py          # FastAPI 应用主逻辑
frontend.html       # 前端页面
requirements.txt    # Python 依赖列表
.env                # 环境变量（不纳入版本控制）
.gitignore          # Git 忽略规则
Readme.md           # 项目文档

```

## 部署与运行

### 环境要求

- Python 3.8 或更高版本
- 有效的 LLM API 密钥（示例中为智谱 AI）

### 安装步骤

1. 克隆代码仓库。
2. 创建虚拟环境并激活。
3. 安装依赖：

```bash
pip install -r requirements.txt
```

1. 在项目根目录下创建 .env 文件，内容如下：

```
ZHIPU_API_KEY=your_api_key_here
```

1. 启动后端服务：

```bash
uvicorn backend:app --reload --port 8000
```

1. 使用浏览器打开 frontend.html 文件，即可进行对话测试。

API 接口说明

端点：POST /chat

请求体（JSON）：

字段 类型 描述
session_id string 会话标识符，用于区分不同用户
message string 用户输入的消息

响应体（JSON）：

字段 类型 描述
reply string 模型生成的回复内容

示例请求：

```json
{
  "session_id": "user_123",
  "message": "你好，请介绍一下自己"
}
```

示例响应：

```json
{
  "reply": "你好，我是AI助手，很高兴为你服务。"
}
```

注意事项

· 请勿将 .env 文件提交至版本控制系统，以防止 API 密钥泄露。

· 默认保留最近 10 轮对话历史作为上下文，避免超出模型 token 限制。

· 若更换 API 提供商，需相应修改 backend.py 中的 URL 和请求格式。

后续扩展方向

· 集成检索增强生成（RAG）能力，支持自定义知识库问答。

· 增加工具调用（Function Calling）功能，实现天气查询、计算等操作。

· 部署至云服务器（如 AWS、阿里云）提供在线演示服务。

许可证

本项目遵循 MIT 许可证。

# 效果展示
[对话示例](screenshot.png)