"""可答性判定层接入 /chat 与 /chat/stream 的离线用例。

本文件在用例内 monkeypatch 覆盖 _judge_core，分别验证：
  拒答（不能答）→ 不调生成模型 + citations 空 + refused=true
  判定 error    → 放行，照常生成
  REFUSAL_DISABLED=1 → 不调判定
  流式拒答      → 只发一个 done、无 delta、不调 call_llm_stream
"""

import json

import pytest

import answerability
import backend
from backend import REFUSAL_MESSAGE, _chat_stream_gen, ChatRequest


def _one_block():
    return [{"content": "检索到的参考内容。", "source": "test_doc.txt",
             "chunk_no": 1, "score": 0.91}]


def test_judge_cannot_answer_skips_generation(client, engine, monkeypatch):
    """判定「不能答」→ 不调生成模型（call_llm 计数 == 0），citations 为空，refused=true。"""
    judge_calls = []

    def _cannot(q, blocks):
        judge_calls.append(q)
        return True

    monkeypatch.setattr(backend, "_judge_core", _cannot)
    engine.calls.clear()
    backend.reset_store()
    resp = client.post("/chat", json={
        "session_id": "r_cannot", "message": "库里查不到的事"})
    assert resp.status_code == 200, resp.text

    body = resp.json()
    assert judge_calls == ["库里查不到的事"]
    assert body["reply"] == REFUSAL_MESSAGE
    # 契约：拒答话术非空，且等于共享判定模块里的固定话术。
    import answerability as _ans
    assert _ans.REFUSAL_MESSAGE, "REFUSAL_MESSAGE 必须非空"
    assert body["reply"] == _ans.REFUSAL_MESSAGE
    assert body["refused"] is True
    assert body["citations"] == []

    assert len(engine.calls) == 0, f"拒答路径不应调生成模型，实际 {len(engine.calls)} 次"


def test_judge_error_still_generates(client, engine, monkeypatch):
    """判定抛异常 → 放行，照常生成（call_llm 计数 == 1）。"""
    def _boom(q, blocks):
        raise RuntimeError("判定服务不可用")

    monkeypatch.setattr(backend, "_judge_core", _boom)
    engine.calls.clear()
    backend.reset_store()
    resp = client.post("/chat", json={
        "session_id": "r_err", "message": "正常问题"})
    assert resp.status_code == 200, resp.text
    assert len(engine.calls) == 1, "判定失败必须放行走真实生成"


def test_refusal_disabled_skips_judge(client, engine, monkeypatch):
    """REFUSAL_DISABLED=1 → 不调判定（_judge_core 计数 == 0），照常生成。"""
    judge_calls = []

    def _counting(q, blocks):
        judge_calls.append(q)
        return True

    monkeypatch.setattr(backend, "_judge_core", _counting)
    monkeypatch.setenv("REFUSAL_DISABLED", "1")
    engine.calls.clear()
    backend.reset_store()
    resp = client.post("/chat", json={
        "session_id": "r_dis", "message": "问题"})
    assert resp.status_code == 200, resp.text
    assert judge_calls == [], "REFUSAL_DISABLED=1 时判定必须被跳过"
    assert len(engine.calls) == 1


def test_stream_refusal_only_done_no_delta(monkeypatch):
    """流式拒答 → 只发一个 done（refused=true、citations=[]），无 delta，不调 call_llm_stream。"""
    llm_calls = []

    def _no_llm(msgs, timing=None):
        llm_calls.append(msgs)
        return iter([])

    monkeypatch.setattr(backend, "_judge_core", lambda q, b: True)
    monkeypatch.setattr(backend, "call_llm_stream", _no_llm)
    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks",
                        lambda q, k=3, timing=None: _one_block())

    req = ChatRequest(session_id="rs_refused", message="问题")
    events = list(_chat_stream_gen(req))

    deltas = [e for e in events if e.startswith("event: delta")]
    dones = [e for e in events if e.startswith("event: done")]
    errors = [e for e in events if e.startswith("event: error")]
    assert deltas == [], "拒答不应发任何 delta"
    assert errors == []
    assert len(dones) == 1, "拒答只应发一个 done"
    assert llm_calls == [], "拒答不调生成模型"

    data = json.loads(dones[0].split("data: ", 1)[1])
    assert data["refused"] is True
    assert data["citations"] == []
    # 流式拒答 done 必须带正文，与 /chat 拒答同值同源
    assert data["reply"] == answerability.REFUSAL_MESSAGE


def test_empty_retrieval_refuses_without_generation(client, engine, monkeypatch):
    """检索返回空 → 不进入生成：refused=true、citations 空、回复固定话术、不调生成模型、空检索直接走拒答路径"""
    judge_calls = []

    def _counting(q, r):
        judge_calls.append(q)
        return True

    monkeypatch.setattr(backend, "_judge_core", _counting)
    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks", lambda *a, **k: [])
    engine.calls.clear()
    backend.reset_store()

    resp = client.post("/chat", json={
        "session_id": "r_empty", "message": "库里没有的问题"})
    assert resp.status_code == 200, resp.text

    body = resp.json()
    assert body["refused"] is True
    assert body["citations"] == []
    assert body["reply"] == answerability.REFUSAL_MESSAGE
    assert judge_calls == [], f"空检索不应触发判定器，实际 {len(judge_calls)} 次"
    assert len(engine.calls) == 0, f"空检索拒答不应调生成模型，实际 {len(engine.calls)} 次"
