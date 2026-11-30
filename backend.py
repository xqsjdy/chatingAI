import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import shutil
import tempfile
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import requests

from vector_store import (
    init_vector_store,
    add_document,
    search_relevant_chunks,
    normalize_source,
)

load_dotenv()

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
if not ZHIPU_API_KEY:
    raise Exception("请在 .env 中设置 ZHIPU_API_KEY")
ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时初始化向量库（改为懒加载，避免 import 时下载/加载嵌入模型）
    init_vector_store()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: Dict[str, List[Dict]] = {}


# 复用同一个 Session，开启连接池，避免每次请求重新握手
_http_session = requests.Session()

# 多轮上下文最大保留的 user 轮数。
# 语义：送入 LLM 的消息中，user 消息条数 == min(该会话累计 user 轮数, MAX_TURNS)。
# 即最多保留最近 MAX_TURNS 轮问答 + 当前这一轮问题；system 恒在最前并被重建。
MAX_TURNS = 5


class ChatRequest(BaseModel):
    session_id: str
    message: str


def _start_of_last_user_window(hist: list, max_turns: int) -> int:
    """返回应截取的起点索引：从最后一个 user（= 当前问题）往前数 max_turns 个
    user 的起点。hist 只含 user/assistant（不含 system）。"""
    start = 0
    user_count = 0
    for i in range(len(hist) - 1, -1, -1):
        if hist[i]["role"] == "user":
            user_count += 1
            if user_count == max_turns:
                start = i
                break
    return start


def _retryable(status_code: int) -> bool:
    """429 和 5xx 属于可重试状态码。"""
    return status_code == 429 or 500 <= status_code < 600


def call_llm(messages: List[Dict]) -> str:
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "glm-4-flash",
        "messages": messages,
        "temperature": 0.2
    }
    for attempt in range(3):  # 最多重试 2 次
        try:
            # 超时：5s 连接、60s 读取；读取失败或超时在下面统一处理
            resp = _http_session.post(ZHIPU_URL, json=payload, headers=headers, timeout=(5, 60))
        except requests.Timeout as e:
            print(f"LLM 调用超时: {e}")
            if attempt == 2:
                raise HTTPException(status_code=504, detail="模型服务响应超时，请稍后重试")
            time.sleep(2 * (attempt + 1))
            continue
        except requests.RequestException as e:
            print(f"LLM 调用异常: {e}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="模型服务异常，请稍后重试")
            time.sleep(2 * (attempt + 1))
            continue

        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]["content"]

        # 出错详情只写日志，不向客户端透出（避免泄露接口内部信息）
        print(f"LLM API Error (attempt {attempt + 1}): status={resp.status_code}, body={resp.text}")
        if _retryable(resp.status_code) and attempt < 2:
            time.sleep(2 * (attempt + 1))
            continue
        raise HTTPException(status_code=502, detail="模型服务不可用，请稍后重试")

    raise HTTPException(status_code=502, detail="模型服务不可用，请稍后重试")


@app.get("/health")
def health():
    return {"status": "ok"}


def reset_store():
    """清空所有会话历史。用于测试隔离（store 实例与嵌入模型跨用例复用，不重建）。"""
    sessions.clear()


@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    # 原始上传名 raw（只作展示与判空）；规范名 norm 由 normalize_source 单点派生。
    # norm 贯穿：suffix 校验与 add_document 的 source 都用**同一个 norm**，
    # 避免 “A.PDF” 与 “a.pdf” 被当成两个文档；file_type 也只从 norm 单次派生。
    raw = file.filename or ""
    if not raw.strip():
        raise HTTPException(400, "上传文件名不能为空")

    norm = normalize_source(raw)
    if norm.endswith(".pdf"):
        file_type = "pdf"
        suffix = ".pdf"
    elif norm.endswith(".txt"):
        file_type = "txt"
        suffix = ".txt"
    else:
        raise HTTPException(400, "仅支持 .pdf 或 .txt 文件")

    # 随机唯一临时文件名，避免并发/重复上传相互覆盖；suffix 为校验出的白名单后缀。
    # source 传规范名 norm（不传 raw）：metadata 存身份、响应另给 raw 作展示，
    # 二者互不复用，避免“文件名被改了”的错觉。add_document 内部再次 normalize 幂等无害，
    # 可防外部脏值；要消灭的只是“用 basename 猜文档名”的语义推导。
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = tmp.name

        added, removed_old = add_document(temp_path, file_type, source=norm)
    except ValueError as e:
        # 业务错误（如空 PDF / 扫描版无文本）→ 422，不当作服务器故障
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"处理失败: {str(e)}")
    finally:
        if temp_path:
            os.remove(temp_path)

    # 回应体明确返回“同名覆盖”语义：removed_old>0 时提示已替换同名文档旧块。
    if removed_old > 0:
        tail = f"（已替换同名文档，旧块 {removed_old} 个已移除）"
    else:
        tail = ""
    # 原名 raw 是展示、规范名 norm 是身份：两者分开，避免“文件名被改成 norm”的错觉。
    return {
        "message": f"成功添加 {added} 个文本块{tail}",
        "added": added,
        "removed_old": removed_old,
        "name": raw,
        "normalized_name": norm,
    }


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")
    session_id = req.session_id
    user_msg = req.message

    # search_relevant_chunks 返回 (内容, 来源, score)
    retrieved = search_relevant_chunks(user_msg, k=3)
    sources = [{"source": src, "score": round(score, 4)} for _, src, score in retrieved]

    # 检索到的资料按 [编号] (来源) 格式化，便于引用校验
    numbered_blocks = []
    for i, (content, src, _score) in enumerate(retrieved, start=1):
        numbered_blocks.append(f"[{i}] ({src})\n{content}")
    context = "\n\n".join(numbered_blocks) if numbered_blocks else ""

    # system 每轮重建：含本轮检索结果；只存 user/assistant 的历史保持干净，
    # 不预塞 system（避免污染 sessions 结构）。
    if context:
        system_prompt = (
            "你是一个友好的AI助手，用中文回复。\n\n"
            "只依据下面的【参考资料】作答，每项资料前有 [编号] 与 (来源)。\n"
            f"【参考资料】\n{context}\n\n"
            "如果参考资料未包含相关内容，必须明确说明未在知识库中找到，不得编造。"
        )
    else:
        system_prompt = (
            "你是一个友好的AI助手，用中文回复。\n\n"
            "本次未检索到相关资料。若无法从已有知识中确认答案，"
            "必须明确说明未在知识库中找到，不得编造。"
        )

    # 先 append 当前 user 再切片。
    hist = sessions.setdefault(session_id, [])
    hist.append({"role": "user", "content": user_msg})

    # 从最后一个 user（= 当前问题）往前数 MAX_TURNS 个 user 的起点，从那里切。
    # 不依赖首项角色，也不用 [-10:]（否则可能把孤立的 assistant 当开头）；
    # 按 user 定位起点则恒为 user 开头，user 数 == min(累计轮数, MAX_TURNS)。
    start = _start_of_last_user_window(hist, MAX_TURNS)
    messages_for_llm = [{"role": "system", "content": system_prompt}] + hist[start:]

    try:
        reply = call_llm(messages_for_llm)
    except Exception:
        # 回滚刚 append 的当前 user，避免下一轮历史出现两条连续 user
        hist.pop()
        raise

    hist.append({"role": "assistant", "content": reply})
    return {"reply": reply, "sources": sources}
