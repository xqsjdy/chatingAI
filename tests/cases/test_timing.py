import pytest

import vector_store
import backend
from langchain_core.documents import Document


class _FakeStore:
    """只实现真实主路径用的 similarity_search_with_score(query, k)。

    pairs 默认给一条 distance=0.1（score=0.9，过阈值 0.5，chunk_index=0→chunk_no=1）；
    T2 注入两条（0.2/0.3 → score 0.8/0.7，都高于 SIMILARITY_THRESHOLD）。
    """
    def __init__(self, pairs=None):
        self.calls = []
        self.pairs = pairs if pairs is not None else [
            (Document(page_content="x",
                      metadata={"chunk_index": 0, "source": "f"}), 0.1),
        ]

    def similarity_search_with_score(self, query, k=0):
        self.calls.append((query, k))
        return list(self.pairs)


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


def test_without_timing_still_works(monkeypatch):
    # T2：不传 timing，向后兼容，不报错、返回 list。
    # 职责划分：这里**只验**"不传 timing 时的返回形态"，不再碰"未初始化"——
    # 未初始化必须抛 VectorStoreNotReady 那条由 test_store_not_init.py 单独覆盖，
    # 两者分开，不在此处假设旧行为。
    fake = _FakeStore(pairs=[
        (Document(page_content="a",
                  metadata={"chunk_index": 0, "source": "f"}), 0.2),  # score 0.8
        (Document(page_content="b",
                  metadata={"chunk_index": 1, "source": "f"}), 0.3),  # score 0.7
    ])
    monkeypatch.setattr(vector_store, "_store", fake)

    result = vector_store.search_relevant_chunks("查询", k=3)

    assert isinstance(result, list)
    assert len(result) == 2
    assert fake.calls
    # 第一条 score = 1 - 0.2 = 0.8（两条都比 SIMILARITY_THRESHOLD 高，均过过滤）
    assert abs(result[0]["score"] - 0.8) < 1e-9, f"top1 score 应≈0.8，实际 {result[0]['score']!r}"

def test_empty_retrieval_still_writes_timing(monkeypatch):
    """空检索早退也必须写 retrieve_ms；重排被跳过时显式写 0.0。
    字段缺失有歧义：分不清"没跑"和"没测"。"""
    fake = _FakeStore(pairs=[])
    monkeypatch.setattr(vector_store, "_store", fake)

    timing = {}
    result = vector_store.search_relevant_chunks("查询", timing=timing)

    assert result == []
    assert "retrieve_ms" in timing, \
        f"空检索也必须写 retrieve_ms，actual keys={list(timing)}"
    assert timing.get("rerank_ms") == 0.0, \
        f"重排被跳过应显式写 0.0，actual={timing.get('rerank_ms')}"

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
