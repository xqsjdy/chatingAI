"""后端流式端点 /chat/stream：call_llm_stream 逐段吐字 + SSE 事件序列。

全部用 monkeypatch 打桩，不调真实模型、不起真实服务（T4 用 TestClient 直连 ASGI）。
"""

import json

import pytest
from fastapi.testclient import TestClient

import backend

from backend import _chat_stream_gen, call_llm_stream

import time

@pytest.fixture(autouse=True)
def _clean_sessions():
    backend.sessions.clear()
    yield
    backend.sessions.clear()


class _FakeStreamResp:
    """模拟 post(...) 返回的可迭代响应：status_code=200 + iter_lines 依次吐 chunk。"""

    def __init__(self, status_code=200, lines=None):
        self.status_code = status_code
        self._lines = list(lines or [])

    def iter_lines(self, decode_unicode=True):
        for ln in self._lines:
            yield ln


def test_call_llm_stream_yields_deltas(monkeypatch):
    """T2：post 返回 200，iter_lines 给两个 data 块 + [DONE]，逐段 yield。"""
    called_with = {}

    class _FakeSession:
        def post(self, *a, **k):
            called_with.update(k)
            lines = [
                'data: {"choices":[{"delta":{"content":"人"}}]}',
                'data: {"choices":[{"delta":{"content":"工"}}]}',
                "data: [DONE]",
            ]
            return _FakeStreamResp(status_code=200, lines=lines)

    fake_sess = _FakeSession()
    monkeypatch.setattr(backend, "_http_session", fake_sess)

    out = list(call_llm_stream([{"role": "user", "content": "hi"}]))
    assert out == ["人", "工"]
    # payload 加了 stream=True
    assert called_with["json"]["stream"] is True
    assert "stream" in called_with


def test_chat_stream_gen_event_sequence(monkeypatch):
    """T1：3 个 delta + 1 个 done；done 带 citations/timing/citation_diag；
    timing 有 first_token_ms 和 total_ms。
    判空检索后走真实生成路径，检索必须非空（空检索已改直拒答）；judge 置能答。"""
    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(
        backend, "call_llm_stream",
        lambda msgs, timing=None: iter(["你", "好", "！"]))
    monkeypatch.setattr(
        backend.vector_store, "search_relevant_chunks",
        lambda q, k=3, timing=None: (timing.update(
            retrieve_ms=1.0, rerank_ms=0.5),
            [{"content": "参考内容", "source": "t.txt", "chunk_no": 1, "score": 0.9}])[1]
        if timing is not None else [{"content": "参考内容", "source": "t.txt",
                                     "chunk_no": 1, "score": 0.9}])

    req = backend.ChatRequest(session_id="s1", message="问题")
    events = list(_chat_stream_gen(req))

    deltas = [e for e in events if e.startswith("event: delta")]
    dones = [e for e in events if e.startswith("event: done")]
    assert len(deltas) == 3
    assert len(dones) == 1

    data = json.loads(dones[0].split("data: ", 1)[1])
    for key in ("citations", "timing", "citation_diag"):
        assert key in data
    assert "first_token_ms" in data["timing"]
    assert "total_ms" in data["timing"]


def test_stream_midway_error_rolls_back_history(monkeypatch):
    """T3：生成器中途抛异常 → 仅 1 个 error 事件、无 done、sessions 无孤立 assistant。
    判空检索后：要走真实生成路径必须检索非空 + judge 能答，才能进入 call_llm_stream。"""

    def _flaky(msgs, timing=None):
        yield "第一段"
        raise RuntimeError("中途断流")

    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(backend, "call_llm_stream", _flaky)
    monkeypatch.setattr(
        backend.vector_store, "search_relevant_chunks",
        lambda q, k=3, timing=None: [{"content": "参考内容", "source": "t.txt",
                                      "chunk_no": 1, "score": 0.9}])

    req = backend.ChatRequest(session_id="s1", message="问题")
    events = list(_chat_stream_gen(req))

    errors = [e for e in events if e.startswith("event: error")]
    dones = [e for e in events if e.startswith("event: done")]
    assert len(errors) == 1
    assert dones == []

    # 回滚后 session 不应残留 assistant
    hist = backend.sessions.get("s1", [])
    roles = [m["role"] for m in hist]
    assert "assistant" not in roles


def test_chat_stream_endpoint_sse(monkeypatch):
    """T4：TestClient 打 /chat/stream，200 + content-type 含 text/event-stream，
    响应体第一个事件是 delta。判空检索后检索非空 + judge 能答才走生成。"""
    backend.sessions.clear()
    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(
        backend, "call_llm_stream",
        lambda msgs, timing=None: iter(["你", "好"]))
    monkeypatch.setattr(
        backend.vector_store, "search_relevant_chunks",
        lambda q, k=3, timing=None: [{"content": "参考内容", "source": "t.txt",
                                       "chunk_no": 1, "score": 0.9}])

    client = TestClient(backend.app)
    resp = client.post("/chat/stream", json={
        "session_id": "s_stream", "message": "问题"})

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "event: delta" in body
    assert "event: done" in body

def test_llm_ms_excludes_pre_llm_stages(monkeypatch):
    """llm_ms 只能覆盖 LLM 段；曾与 total_ms 同锚，把检索/重排/判定都算进了 LLM。"""
    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(backend, "call_llm_stream",
                        lambda msgs, timing=None: iter(["好"]))

    def _slow_search(q, k=3, timing=None):
        time.sleep(0.15)
        return [{"content": "参考内容", "source": "t.txt",
                 "chunk_no": 1, "score": 0.9}]

    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks", _slow_search)

    events = list(_chat_stream_gen(
        backend.ChatRequest(session_id="ts_llmms", message="问题")))
    done = json.loads(
        [e for e in events if e.startswith("event: done")][0].split("data: ", 1)[1])

    gap = done["timing"]["total_ms"] - done["timing"]["llm_ms"]
    assert gap >= 100, f"llm_ms 把检索时间算进去了，gap={gap}"

    events = list(_chat_stream_gen(
        backend.ChatRequest(session_id="ts_total", message="问题")))
    done = json.loads(
        [e for e in events if e.startswith("event: done")][0].split("data: ", 1)[1])

    assert done["timing"]["total_ms"] >= 2000.0, \
        f"total_ms 必须覆盖检索+重排，actual={done['timing']['total_ms']}"

def test_llm_ms_excludes_pre_llm_stages(monkeypatch):
    """llm_ms 只能覆盖 LLM 段；曾与 total_ms 同锚，把检索/重排/判定都算进了 LLM。"""
    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(backend, "call_llm_stream",
                        lambda msgs, timing=None: iter(["好"]))

    def _slow_search(q, k=3, timing=None):
        time.sleep(0.15)                      # 模拟检索/重排真实耗时
        return [{"content": "参考内容", "source": "t.txt",
                 "chunk_no": 1, "score": 0.9}]

    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks", _slow_search)

    events = list(_chat_stream_gen(
        backend.ChatRequest(session_id="ts_llmms", message="问题")))
    done = json.loads(
        [e for e in events if e.startswith("event: done")][0].split("data: ", 1)[1])

    gap = done["timing"]["total_ms"] - done["timing"]["llm_ms"]
    assert gap >= 100, f"llm_ms 把检索时间算进去了，gap={gap}"
