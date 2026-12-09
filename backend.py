import asyncio
import os
import re
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import shutil
import tempfile
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import requests

import vector_store

load_dotenv()

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
if not ZHIPU_API_KEY:
    raise Exception("请在 .env 中设置 ZHIPU_API_KEY")
ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时初始化向量库（改为懒加载，避免 import 时下载/加载嵌入模型）
    vector_store.init_vector_store()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: Dict[str, List[Dict]] = {}

# 上传异步任务表：task_id -> 任务记录
TASKS: Dict[str, dict] = {}
_tasks_lock = asyncio.Lock()

# 正在执行的后台任务强引用集：asyncio 只保留弱引用，不持有的话 task
# 可能在执行中被 GC 回收，现象是偶发永远停在 pending（最难查的一类 bug）。
_running: set[asyncio.Task] = set()

# 上传落盘目录（B1 只落盘+建任务，后台处理 B2 实现）
UPLOAD_DIR = Path("uploads")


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
    start = None
    user_count = 0
    for i in range(len(hist) - 1, -1, -1):
        if hist[i]["role"] == "user":
            user_count += 1
            if user_count == max_turns:
                start = i
                break
    # 没数够 max_turns 个 user（含开头被 assistant 污染的情况）时，
    # 起点推进到第一个 user 上：落点必须是 user，不能是孤立 assistant。
    if start is None:
        start = 0
        while start < len(hist) and hist[start]["role"] != "user":
            start += 1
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


_ZHIPU_HEADERS = {
    "Authorization": f"Bearer {ZHIPU_API_KEY}",
    "Content-Type": "application/json",
}


def call_llm_stream(messages: List[Dict], timing: dict | None = None):
    """同步生成器：把流式响应按 delta.content 逐段 yield。

    连接阶段（post 抛异常 / 非 200）允许重试最多 3 次，失败 raise HTTPException
    （语义与 call_llm 一致）；拿到 200 后进入吐字阶段，此后不再重试，出错直接抛。
    """
    payload = {
        "model": "glm-4-flash",
        "messages": messages,
        "temperature": 0.2,
        "stream": True,
    }
    resp = None
    for attempt in range(3):
        try:
            resp = _http_session.post(
                ZHIPU_URL, json=payload, headers=_ZHIPU_HEADERS, timeout=(5, 60),
                stream=True)
        except requests.Timeout as e:
            print(f"LLM 流式连接超时: {e}")
            if attempt == 2:
                raise HTTPException(status_code=504, detail="模型服务响应超时，请稍后重试")
            time.sleep(2 * (attempt + 1))
            continue
        except requests.RequestException as e:
            print(f"LLM 流式连接异常: {e}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="模型服务异常，请稍后重试")
            time.sleep(2 * (attempt + 1))
            continue

        if resp.status_code == 200:
            break

        print(f"LLM 流式 API Error (attempt {attempt + 1}): "
              f"status={resp.status_code}, body={resp.text}")
        if _retryable(resp.status_code) and attempt < 2:
            time.sleep(2 * (attempt + 1))
            continue
        raise HTTPException(status_code=502, detail="模型服务不可用，请稍后重试")

    if resp is None:
        raise HTTPException(status_code=502, detail="模型服务不可用，请稍后重试")

    # 拿到 200 后不再重试：逐行解析，出错直接抛
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        delta = obj.get("choices", [{}])[0].get("delta", {}).get("content")
        if delta:
            yield delta


def _sse(event: str, payload: dict) -> str:
    """拼一条 SSE 帧：event/data 两行 + 空行。json.dumps 会把 token 里的 \n 转义，单行安全。"""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _chat_stream_gen(req: ChatRequest):
    """同步生成器：产出 SSE 事件序列，事件顺序见规格。

    delta 逐段吐字 → done（citations/timing/citation_diag）
    或 error（检索异常 / 流中途异常，均回滚当前 user）。
    开流时刻用于 first_token_ms；异常回滚与 /chat 语义一致。
    """
    t_stream_start = time.perf_counter()
    session_id = req.session_id
    user_msg = req.message
    timing = {}

    # 检索（复用现有 messages 组装 + 窗口起点，与 /chat 同一路径）
    try:
        retrieved = vector_store.search_relevant_chunks(user_msg, k=3, timing=timing)
    except Exception as e:
        yield _sse("error", {"detail": str(e)})
        return

    numbered_blocks = []
    for i, r in enumerate(retrieved, start=1):
        numbered_blocks.append(f"[{i}] ({r['source']})\n{r['content']}")
    context = "\n\n".join(numbered_blocks) if numbered_blocks else ""

    if context:
        system_prompt = (
            "你是一个友好的AI助手，用中文回复。\n\n"
            "只依据下面的【参考资料】作答，每项资料前有 [编号] 与 (来源)。\n"
            "引用规则：每一句用到了资料的陈述，在句末标出对应编号，如 [1]；"
            "用到多条就写 [1][2]；不要写成 [1,2] 或 [1-3]，只能一个编号一个方括号；"
            "只能使用【参考资料】里出现过的编号，不许编造。\n"
            f"【参考资料】\n{context}\n\n"
            "如果参考资料未包含相关内容，必须明确说明未在知识库中找到，不得编造。"
        )
    else:
        system_prompt = (
            "你是一个友好的AI助手，用中文回复。\n\n"
            "本次未检索到相关资料。若无法从已有知识中确认答案，"
            "必须明确说明未在知识库中找到，不得编造。"
        )

    hist = sessions.setdefault(session_id, [])
    hist.append({"role": "user", "content": user_msg})
    start = _start_of_last_user_window(hist, MAX_TURNS)
    messages_for_llm = [{"role": "system", "content": system_prompt}] + hist[start:]

    parts = []
    first_token_ms = None
    try:
        for chunk in call_llm_stream(messages_for_llm, timing=timing):
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t_stream_start) * 1000
            parts.append(chunk)
            yield _sse("delta", {"text": chunk})
    except Exception as e:
        hist.pop()
        timing["first_token_ms"] = first_token_ms or 0.0
        yield _sse("error", {"detail": str(e)})
        return

    reply = "".join(parts)
    hist.append({"role": "assistant", "content": reply})
    t_end = time.perf_counter()
    timing["first_token_ms"] = first_token_ms or 0.0
    timing["llm_ms"] = (t_end - t_stream_start) * 1000
    timing["total_ms"] = (t_end - t_stream_start) * 1000
    indices, diag = parse_citations(reply, max_index=len(retrieved))
    citations = build_citations(reply, retrieved, indices)
    yield _sse("done", {
        "citations": citations,
        "timing": timing,
        "citation_diag": diag,
    })


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    return StreamingResponse(_chat_stream_gen(req), media_type="text/event-stream")


def reset_store():
    """清空所有会话历史。用于测试隔离（store 实例与嵌入模型跨用例复用，不重建）。"""
    sessions.clear()




async def _set_status(task_id: str, status: str, **extra) -> None:
    """统一状态写入口。只在事件循环里调用（await 位置），不在 worker 线程碰任务表。"""
    async with _tasks_lock:
        t = TASKS.get(task_id)
        if t is None:
            return          # 任务已被清理，静默忽略，不许抛
        t["status"] = status
        t.update(extra)
        t["updated_at"] = datetime.now().isoformat()


_PUBLIC_FIELDS = ("task_id", "status", "filename", "normalized_name",
                  "created_at", "updated_at", "added", "removed_old", "error")


def _public_view(task: dict) -> dict:
    """对外白名单视图：只泄漏公开字段，过滤 path / file_type 等内部键。

    added/removed_old 是 ready 任务的入库结果（供前端按 added 组装展示文案）；
    message 不进白名单——文案不产出 API，前端要显示自行按 added 拼。
    """
    return {k: task[k] for k in _PUBLIC_FIELDS if k in task}


async def _process_task(task_id: str) -> None:
    t = TASKS.get(task_id)
    if t is None:
        return
    try:
        await _set_status(task_id, "parsing")
        text = await asyncio.to_thread(vector_store.parse_document, t["path"], t["file_type"])
        await _set_status(task_id, "chunking")
        chunks = await asyncio.to_thread(vector_store.split_document, text)
        await _set_status(task_id, "embedding")
        added, removed_old = await asyncio.to_thread(
            vector_store.store_chunks, chunks, t["normalized_name"])
        await _set_status(task_id, "ready", added=added, removed_old=removed_old)
    except Exception as e:
        await _set_status(task_id, "failed",
                          error=f"{type(e).__name__}: {str(e)[:200]}")


@app.post("/upload", status_code=202)
async def upload_file(file: UploadFile = File(...)):
    # 原始上传名 raw（只作展示与判空）；规范名 norm 由 normalize_source 单点派生。
    # norm 贯穿：suffix 校验与落盘后缀都用**同一个 norm**，
    # 避免 “A.PDF” 与 “a.pdf” 被当成两个文档；file_type 也只从 norm 单次派生。
    raw = file.filename or ""
    if not raw.strip():
        raise HTTPException(400, "上传文件名不能为空")

    norm = vector_store.normalize_source(raw)
    if norm.endswith(".pdf"):
        file_type = "pdf"
        suffix = ".pdf"
    elif norm.endswith(".txt"):
        file_type = "txt"
        suffix = ".txt"
    else:
        raise HTTPException(400, "仅支持 .pdf 或 .txt 文件")

    # 任务落盘：uploads/{task_id}{后缀}。分块写入（1MB/块），不一次性 read() 进内存。
    # 必须在 return 之前完成落盘（UploadFile 请求结束即失效，不能放到后台）。
    task_id = uuid.uuid4().hex
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = UPLOAD_DIR / f"{task_id}{suffix}"
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as e:
        raise HTTPException(500, f"落盘失败: {str(e)}")

    # 内容为空（0 字节）→ 422（语义不变；B1 不解析内容，只按字节数判空）
    if dest_path.stat().st_size == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(422, "文件内容不能为空")

    now = datetime.now().isoformat()
    async with _tasks_lock:
        TASKS[task_id] = {
            "task_id": task_id,
            "status": "pending",
            "filename": raw,          # 展示用原名（如 "报告.PDF"）
            "normalized_name": norm,  # 入库身份（如 "报告.pdf"）
            "path": str(dest_path),   # 内部字段：落盘文件的绝对路径（对外过滤）
            "file_type": file_type,   # 内部字段：已校验的类型（对外过滤）
            "created_at": now,
            "updated_at": now,
            "error": None,
        }

    # 在 return 202 之前启动后台处理任务。持有强引用（_running），
    # 避免 asyncio 弱引用导致 task 在执行中被 GC 回收而永远停在 pending。
    task = asyncio.create_task(_process_task(task_id))
    _running.add(task)
    task.add_done_callback(_running.discard)

    return {
        "task_id": task_id,
        "status": "pending",
        "filename": raw,
        "normalized_name": norm,
        "created_at": now,
    }


@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    async with _tasks_lock:
        task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(404, f"未知的 task_id: {task_id}")
    return _public_view(task)


CITATION_INDEX_BASE = 1

# 范围跨度判据：跨度超过这个上限才认为是“荒谬跨度”（模型笔误），整段丢并记 wide_range。
# 不能用 max_index（检索块数）去卡跨度——k=3 但只检索到 2 块时 [1-3] 的 1、2 都有效，
# 只有上界越界；用 max_index 判会把整段误杀成空。
# 放宽后也不能“什么都展开”：[1-99] 这种偏差几十的仍整段丢。
_RANGE_SPAN_CAP = 50


# 块扫描：找出所有 [ ... ]、【 ... 】、［ ... ］，捕获括号内文本 body。
# 左右括号一一配对（[ 对 ]、【 对 】、［ 对 ］），[1】 这种错配不算引用。
# 非贪婪 + 到首个闭合括号为止，避免 [1][2] 被吞成一个块。
_CITATION_BLOCK_RE = re.compile(
    r"\[([^\[\]]*)\]"
    r"|【([^【】]*)】"
    r"|［([^［］]*)］"
)


# 圈码 ①-⑳（U+2460-U+2473）
_CIRCLED_RE = re.compile(r"[\N{CIRCLED DIGIT ONE}-\N{CIRCLED NUMBER TWENTY}]")


# 全角数字与全角/变体分隔符统一到半角，便于语法判定。
_FULLWIDTH_MAP = {
    # 全角数字 ０-９ → 0-9
    **{chr(0xFF10 + i): str(i) for i in range(10)},
    # 全角点号 / 逗号 / 顿号 / 中黑 → , 或 .
    "．": ".",
    "，": ",",
    "、": ",",
    "・": ",",
    # 全角连字符、减号、em 破折号 → -
    "－": "-",
    "−": "-",
    "—": "-",
}
_FULLWIDTH_TRANS = str.maketrans(_FULLWIDTH_MAP)


def _parse_one_block(body: str, max_index: int, indices: list, diag: dict):
    """
    处理一个 [body] / 【body】 块（body 已归一化）。
    语法判定顺序不可颠倒：圈码 → labelled → bad_range → 完全忽略；
    之后对每个元素逐个判定（不是整块判定）。
    """
    # 1) 含圈码 ①-⑳ → circled
    if _CIRCLED_RE.search(body):
        _add_unparsed(diag, "circled", body)
        return

    has_digit = any(ch.isdigit() for ch in body)
    # 2) 含字母/汉字 且 含数字 → labelled（如 [ref 1]、[资料1]）
    if has_digit and any(ch.isalpha() for ch in body):
        _add_unparsed(diag, "labelled", body)
        return

    # 3) 不含数字也不含圈码 → 完全忽略，不计数（如 [注]、[说明]）
    if not has_digit:
        return

    # 到这里只剩 数字 + 分隔符。结构校验：
    # 逗号（、与，已归一化为 ,）分隔的每一段必须是「数字」或「数字-数字」，
    # 否则是非法分隔符 → bad_range（如 [1-]、[-3]、[1--2]）。
    tokens = [t.strip() for t in body.split(",")]
    for tok in tokens:
        if not (re.fullmatch(r"\d+", tok) or re.fullmatch(r"\d+-\d+", tok)):
            _add_unparsed(diag, "bad_range", body)
            return

    # 4) 逐个元素判定（不是整块判定）
    for tok in tokens:
        if re.fullmatch(r"\d+", tok):
            n = int(tok)
            if CITATION_INDEX_BASE <= n <= max_index + (CITATION_INDEX_BASE - 1):
                indices.append(n)
            else:
                diag["out_of_range"].append(n)
        else:  # 数字-数字 范围
            a_s, b_s = tok.split("-")
            a, b = int(a_s), int(b_s)
            span = b - a + 1
            if span <= _RANGE_SPAN_CAP:
                # 跨度在合理范围：展开后逐个编号按 base 判合法/越界
                for n in range(a, b + 1):
                    if CITATION_INDEX_BASE <= n <= max_index + (CITATION_INDEX_BASE - 1):
                        indices.append(n)
                    else:
                        diag["out_of_range"].append(n)
            else:
                # 跨度超 _RANGE_SPAN_CAP → 荒谬跨度，整段丢，记 wide_range。
                # 用 continue 而不是 return：块里可能还有 [1-99,2] 的后续 token 要处理。
                _add_unparsed(diag, "wide_range", body)
                continue



def _add_unparsed(diag: dict, kind: str, raw: str):
    diag["unparsed"].append({"kind": kind, "raw": raw})
    diag["parse_fail_count"] = len(diag["unparsed"])


def parse_citations(answer: str, max_index: int):
    """
    扫描回答里的 [ ... ] 与 【 ... 】，解析出有效编号列表，并给出诊断信息。

    返回 (indices: list[int], diag: dict)。
    diag 结构：
      parsed: 最终有效编号个数
      out_of_range: 语法合法但编号不存在（去重升序）
      unparsed: [{kind, raw}, ...]，kind ∈ 五种
      parse_fail_count: == len(unparsed)
    """
    indices = []
    diag = {
        "parsed": 0,
        "out_of_range": [],
        "unparsed": [],
        "parse_fail_count": 0,
    }
    for m in _CITATION_BLOCK_RE.finditer(answer):
        # 三种括号轮流匹配，只有一个 group 非 None
        body = next(g for g in m.groups() if g is not None).translate(_FULLWIDTH_TRANS)
        _parse_one_block(body, max_index, indices, diag)
    indices = sorted(set(indices))
    diag["out_of_range"] = sorted(set(diag["out_of_range"]))
    diag["parsed"] = len(indices)
    return indices, diag


def parse_citation_indices(answer: str, max_index: int) -> list[int]:
    """向后兼容：等价于 parse_citations(answer, max_index)[0]。"""
    return parse_citations(answer, max_index)[0]


def build_citations(answer: str, retrieved: list[dict], indices: list[int] | None = None) -> list[dict]:
    """把回答里标的编号映射成引用列表；retrieved 为空直接返回 []。

    indices 为 None 时内部自己解析；传了则直接用（避免 /chat 重复解析）。
    """
    if not retrieved:
        return []
    if indices is None:
        indices = parse_citation_indices(answer, max_index=len(retrieved))
    citations = []
    for n in indices:
        # n 是 1-base，转 retrieved 下标：n - CITATION_INDEX_BASE
        r = retrieved[n - CITATION_INDEX_BASE]
        content = r["content"]
        snippet = content[:120] + ("…" if len(content) > 120 else "")
        citations.append({
            "index": n,
            "filename": r["source"],
            "chunk_no": r["chunk_no"],
            "score": round(r["score"], 4),
            "snippet": snippet,
        })
    return citations


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")
    t_start = time.perf_counter()
    session_id = req.session_id
    user_msg = req.message
    timing = {}

    # search_relevant_chunks 返回 list[dict]，字段 {content, source, chunk_no, score}
    retrieved = vector_store.search_relevant_chunks(user_msg, k=3, timing=timing)

    # 检索到的资料按 [编号] (来源) 格式化，便于引用校验
    numbered_blocks = []
    for i, r in enumerate(retrieved, start=1):
        numbered_blocks.append(f"[{i}] ({r['source']})\n{r['content']}")
    context = "\n\n".join(numbered_blocks) if numbered_blocks else ""

    # system 每轮重建：含本轮检索结果；只存 user/assistant 的历史保持干净，
    # 不预塞 system（避免污染 sessions 结构）。
    if context:
        system_prompt = (
            "你是一个友好的AI助手，用中文回复。\n\n"
            "只依据下面的【参考资料】作答，每项资料前有 [编号] 与 (来源)。\n"
            "引用规则：每一句用到了资料的陈述，在句末标出对应编号，如 [1]；"
            "用到多条就写 [1][2]；不要写成 [1,2] 或 [1-3]，只能一个编号一个方括号；"
            "只能使用【参考资料】里出现过的编号，不许编造。\n"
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

    t_a = time.perf_counter()
    try:
        reply = call_llm(messages_for_llm)
    except Exception:
        # 回滚刚 append 的当前 user，避免下一轮历史出现两条连续 user
        # （异常路径不填 llm_ms/total_ms，直接抛给上层）
        hist.pop()
        raise

    hist.append({"role": "assistant", "content": reply})
    t_b = time.perf_counter()
    indices, diag = parse_citations(reply, max_index=len(retrieved))
    citations = build_citations(reply, retrieved, indices)
    # 诊断日志：out_of_range 或 unparsed 非空时打一行，两者都空不打。
    # 截断只作用于 print：列表只打前 10 项，超出加 (共N个)/(共N条)；
    # diag 数据本身不动，citation_diag 返回值保持完整。
    if diag["out_of_range"] or diag["unparsed"]:
        oor_items = list(diag["out_of_range"])
        oor_head = ",".join(str(n) for n in oor_items[:10])
        if len(oor_items) > 10:
            oor = f"{oor_head} ...(共{len(oor_items)}个)"
        else:
            oor = oor_head
        up_items = list(diag["unparsed"])
        up_head = ",".join(f"{u['kind']}:{u['raw']}" for u in up_items[:10])
        if len(up_items) > 10:
            unparsed = f"{up_head} ...(共{len(up_items)}条)"
        else:
            unparsed = up_head
        print(f"[citation_diag] out_of_range=[{oor}] unparsed=[{unparsed}]")
    timing["llm_ms"] = (t_b - t_a) * 1000
    timing["total_ms"] = (t_b - t_start) * 1000
    return {"reply": reply, "citations": citations, "citation_diag": diag, "timing": timing}
