import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import requests
import shutil
from vector_store import init_vector_store, add_document, search_relevant_chunks

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_vector_store()

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
if not ZHIPU_API_KEY:
    raise Exception("请在 .env 中设置 ZHIPU_API_KEY")
ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

sessions: Dict[str, List[Dict]] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


def call_llm(messages: List[Dict]) -> str:
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "glm-4-flash",
        "messages": messages,
        "temperature": 0.7
    }
    resp = requests.post(ZHIPU_URL, json=payload, headers=headers)
    if resp.status_code != 200:
        print("API Error:", resp.text)
        raise Exception(f"API 错误: {resp.text}")
    data = resp.json()
    return data["choices"][0]["message"]["content"]


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.filename.endswith('.pdf'):
        file_type = "pdf"
    elif file.filename.endswith('.txt'):
        file_type = "txt"
    else:
        raise HTTPException(400, "仅支持 .pdf 或 .txt 文件")

    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        chunk_count = add_document(temp_path, file_type)
    except Exception as e:
        os.remove(temp_path)
        raise HTTPException(500, f"处理失败: {str(e)}")

    os.remove(temp_path)
    return {"message": f"成功添加 {chunk_count} 个文本块"}


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400,detail = "消息不能为空")
    session_id = req.session_id
    user_msg = req.message

    retrieved = search_relevant_chunks(user_msg, k=3)
    context = "\n\n".join(retrieved) if retrieved else ""

    system_prompt = "你是一个友好的AI助手，用中文回复。"
    if context:
        system_prompt += f"\n\n以下是与问题相关的参考资料：\n{context}\n\n请基于参考资料回答。如果资料不足，则用自己的知识。"

    if session_id not in sessions:
        sessions[session_id] = [{"role": "system", "content": system_prompt}]
    else:
        if sessions[session_id] and sessions[session_id][0]["role"] == "system":
            sessions[session_id][0]["content"] = system_prompt
        else:
            sessions[session_id].insert(0, {"role": "system", "content": system_prompt})

    sessions[session_id].append({"role": "user", "content": user_msg})
    history_for_llm = sessions[session_id][-10:]
    reply = call_llm(history_for_llm)
    sessions[session_id].append({"role": "assistant", "content": reply})
    return {"reply": reply}