
import pytest

import backend

CTX = [{
    "content": "第九十二条　进口的食品、食品添加剂、食品相关产品应当符合我国食品安全国家标准。",
    "source": "食品安全法.txt",
    "chunk_no": 60,
    "score": 0.7034,
}]

OTHER = [{
    "content": "第一百三十五条　违反本法规定，造成人身、财产或者其他损害的，依法承担赔偿责任。",
    "source": "食品安全法.txt",
    "chunk_no": 120,
    "score": 0.9123,
}]


@pytest.fixture(autouse=True)
def _clean_sessions():
    backend.sessions.clear()
    yield
    backend.sessions.clear()


def _turns(n: int) -> list[dict]:
    out = []
    for i in range(1, n + 1):
        out.append({"role": "user", "content": f"问题{i}"})
        out.append({"role": "assistant", "content": f"回答{i}"})
    return out


def _run_turns(monkeypatch, n: int, retrieved=None):
    seen: list[list[dict]] = []
    monkeypatch.setattr(backend, "call_llm",
                        lambda msgs: (seen.append(msgs), "回答[1]")[1])
    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks",
                        lambda q, k=3, timing=None: list(retrieved if retrieved is not None else CTX))
    for i in range(1, n + 1):
        backend.chat(backend.ChatRequest(session_id="s1", message=f"问题{i}"))
    return seen


class TestWindowStart:
    def test_empty_hist(self):
        assert backend._start_of_last_user_window([], 5) == 0

    def test_fewer_users_than_max(self):
        assert backend._start_of_last_user_window(_turns(2), 5) == 0

    def test_exactly_max_users(self):
        assert backend._start_of_last_user_window(_turns(5), 5) == 0

    def test_six_turns_keeps_last_five(self):
        hist = _turns(6)
        start = backend._start_of_last_user_window(hist, 5)
        assert hist[start]["role"] == "user"
        assert hist[start]["content"] == "问题2"
        assert sum(h["role"] == "user" for h in hist[start:]) == 5


class TestChatContext:
    @pytest.mark.parametrize("n", [1, 5, 6, 12])
    def test_system_always_first_and_never_cut(self, monkeypatch, n):
        msgs = _run_turns(monkeypatch, n)[-1]
        assert msgs[0]["role"] == "system"
        assert "【参考资料】" in msgs[0]["content"]
        assert sum(m["role"] == "system" for m in msgs) == 1
        assert sum(m["role"] == "user" for m in msgs) == min(n, backend.MAX_TURNS)

    def test_system_is_rebuilt_per_turn_not_reused(self, monkeypatch):
        seen = _run_turns(monkeypatch, 5)
        assert "第九十二条" in seen[-1][0]["content"]

        monkeypatch.setattr(backend.vector_store, "search_relevant_chunks",
                            lambda q, k=3, timing=None: list(OTHER))
        backend.chat(backend.ChatRequest(session_id="s1", message="问题6"))

        assert "第一百三十五条" in seen[-1][0]["content"]
        assert "第九十二条" not in seen[-1][0]["content"]

    def test_sessions_store_only_user_and_assistant(self, monkeypatch):
        _run_turns(monkeypatch, 6)
        hist = backend.sessions["s1"]
        assert len(hist) == 12
        assert {m["role"] for m in hist} == {"user", "assistant"}
        assert all("【参考资料】" not in m["content"] for m in hist)

    def test_current_question_is_last_user(self, monkeypatch):
        msgs = _run_turns(monkeypatch, 6)[-1]
        users = [m for m in msgs if m["role"] == "user"]
        assert users[-1]["content"] == "问题6"
        assert users[0]["content"] == "问题2"
