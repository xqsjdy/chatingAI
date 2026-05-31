from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
from dotenv import load_dotenv
load_dotenv()
import requests
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
print(ZHIPU_API_KEY)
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

    print("Status:", resp.status_code)
    if resp.status_code != 200:
        print("Error:", resp.text)
        raise Exception(f"API 返回错误: {resp.text}")

    data = resp.json()
    return data["choices"][0]["message"]["content"]


@app.post("/chat")
def chat(req: ChatRequest):
    session_id = req.session_id
    user_msg = req.message

    if session_id not in sessions:
        sessions[session_id] = [
            {"role": "system", "content": "你是一个友好的AI助手，用中文回复。"}
        ]

    sessions[session_id].append({"role": "user", "content": user_msg})
    history_for_llm = sessions[session_id][-10:]

    reply = call_llm(history_for_llm)

    sessions[session_id].append({"role": "assistant", "content": reply})
    return {"reply": reply}