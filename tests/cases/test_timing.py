"""四段计时：retrieve / rerank / llm / total 写入 timing dict。

只 patch vector_store._store（不 patch _embedding），沿用真实 similarity_search_with_score 主路径；
rerank 恒等由 conftest 的 RERANK_DISABLED=1 提供。离线确定性，不加载模型、不起服务。
"""

import pytest

import vector_store
import backend
from langchain_core.documents import Document


class _FakeStore:
    """只实现真实主路径用的 similarity_search_with_score(query, k)。"""
    def __init__(self):
        self.calls = []

    def similarity_search_with_score(self, query, k=0):
        self.calls.append((query, k))
        # distance=0.1 → score=0.9 > threshold=0.5，能过过滤；chunk_index=0 → chunk_no=1
        doc = Document(
            page_content="x",
            metadata={"chunk_index": 0, "source": "f"},
        )
        return [(doc, 0.1)]


def _clean_store():
    vector_store._store = None


def test_timing_dict_has_retrieve_and_rerank_ms(monkeypatch):
    # T1：传 timing={} 调用，retrieve_ms / rerank_ms 都被写入，float 且 >=0
    fake = _FakeStore()
    monkeypatch.setattr(vector_store, "_store", fake)

    timing = {}
    result = vector_store.search_relevant_chunks("查询", k=3, timing=timing)

    # 真实主路径被调用，结果能过过滤到 rerank
    assert fake.calls
    assert len(result) == 1
    assert result[0]["chunk_no"] == 1
    # 两个耗时都写进 timing，是 float 且不小于 0
    assert "retrieve_ms" in timing
    assert "rerank_ms" in timing
    assert isinstance(timing["retrieve_ms"], float)
    assert isinstance(timing["rerank_ms"], float)
    assert timing["retrieve_ms"] >= 0
    assert timing["rerank_ms"] >= 0


def test_without_timing_still_works():
    # T2：不传 timing，向后兼容，不报错、返回 list
    vector_store._store = None
    try:
        result = vector_store.search_relevant_chunks("查询", k=3)
    finally:
        _clean_store()
    assert isinstance(result, list)


def test_chat_return_has_all_timing_keys(monkeypatch):
    # T3：/chat 返回体带 timing，四个 key 都在
    backend.sessions.clear()
    monkeypatch.setattr(backend, "call_llm", lambda msgs: "回答[1]")
    monkeypatch.setattr(
        backend.vector_store, "search_relevant_chunks",
        lambda q, k=3, timing=None: (timing.update(
            retrieve_ms=1.0, rerank_ms=0.5), [])[1])

    resp = backend.chat(backend.ChatRequest(session_id="s1", message="问题"))
    assert "timing" in resp
    for key in ("retrieve_ms", "rerank_ms", "llm_ms", "total_ms"):
        assert key in resp["timing"]
        assert isinstance(resp["timing"][key], float)
        assert resp["timing"][key] >= 0
