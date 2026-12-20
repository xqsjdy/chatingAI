"""_start_of_last_user_window 的起点防御：返回的起点必须落在 user 上。

对应用例：
  A [assistant, user] → 1（跳过开头 assistant，起点仍是 user）
  B 正常历史 → 0
  C 6 轮完整历史, max_turns=5 → 第 2 个 user 的 index
  D 集成：sessions 开头被注入 assistant 时，传给模型的 messages[1] 必须是 user
"""

from pathlib import Path

import pytest

import backend


def _hist(roles: list[str]) -> list[dict]:
    return [{"role": r, "content": f"c{i}"} for i, r in enumerate(roles)]


def test_skip_leading_assistant():
    # A：hist 开头是 assistant → 起点必须落在 user 上（1）
    assert backend._start_of_last_user_window(_hist(["assistant", "user"]), 5) == 1


def test_normal_hist_starts_at_zero():
    # B：正常 user 开头历史 → 起点 0
    assert backend._start_of_last_user_window(
        _hist(["user", "assistant", "user", "assistant"]), 5) == 0


def test_six_rounds_max_five_window():
    # C：6 轮完整历史, max_turns=5 → 起点是第 2 个 user 的 index（user 在 0,2,4,6,8,10）
    hist = _hist(["user", "assistant"] * 6)
    start = backend._start_of_last_user_window(hist, 5)
    assert hist[start]["role"] == "user"
    assert start == 2


@pytest.fixture(autouse=True)
def _clean_sessions():
    backend.sessions.clear()
    yield
    backend.sessions.clear()


def test_chat_first_message_to_model_is_user(monkeypatch):
    """D（集成）：sessions 开头被注入 assistant 时，传给模型的 messages[1] 必须是 user。
    messages[0] 是 system；第一条对话消息必须 user，不能是被污染的 assistant。
    判空检索后要走生成必须检索非空 + judge 能答，此处与拒答特性无关，检索给一条。"""
    seen: list[list[dict]] = []
    monkeypatch.setattr(backend, "_judge_core", lambda q, r: False)
    monkeypatch.setattr(backend, "call_llm",
                        lambda msgs: (seen.append(msgs), "回答")[1])
    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks",
                        lambda q, k=3, timing=None: [{"content": "参考内容",
                                                     "source": "t.txt",
                                                     "chunk_no": 1, "score": 0.9}])

    session_id = "s_a"
    backend.sessions[session_id] = [{"role": "assistant", "content": "污染"}]
    backend.chat(backend.ChatRequest(session_id=session_id, message="问题"))

    msgs = seen[-1]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
