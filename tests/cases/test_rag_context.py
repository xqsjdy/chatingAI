"""
回归测试：多轮对话上下文在第 6 轮之后仍然生效（P0 缺陷回归证据）。

历史缺陷：原实现 `history = sessions[sid][-10:]` 直接对整条列表取尾，而 sessions 结构为
[system, user, assistant, ...]。当轮数升高后，-10 切片会从列表中段截取，可能：
  1) 把位于 [0] 的 system（装着本轮检索到的资料与“不得编造”约束）挤出窗口；
  2) 切片首项变成孤立的 assistant（截断位置不在 user 处）。
结果：第 6 轮起 RAG 完全失效、模型退回纯聊天，但外部看起来一切正常。

修复后（P1-8 规格）：
  - sessions 只存 user/assistant 原始问答，不预塞 system；
  - system 每轮重建（含本轮检索结果），恒在 messages[0]；
  - 切片从“最后一个 user（=当前问题）”往前数 MAX_TURNS 个 user 的起点，
    从那里切到末尾——User 条数 == min(累计轮数, MAX_TURNS)，起点恒为 user。

性能约束（用户明确要求）：
  - TestClient 与 engine 均为 session 级复用（只跑一次 lifespan，不会每次重载
    bge 模型，避免 CI 从 60s 变 5 分钟）；
  - 用例之间只 backend.reset_store() + 换 persist_dir，底层模型对象不重建。
"""
import pytest

import backend
from backend import MAX_TURNS


def _roles(msgs):
    return [m["role"] for m in msgs]


def _users(msgs):
    return [m for m in msgs if m["role"] == "user"]


def _user_contents(msgs):
    return [m["content"] for m in msgs if m["role"] == "user"]


# engine / client 均为 conftest 提供的 session 级共享 fixture：
# 整个测试过程只建一个 TestClient、lifespan/模型加载只跑一次（复用，不重建），
# 因此这里不再重复定义。


def _say(client, session_id: str, text: str):
    resp = client.post("/chat", json={"session_id": session_id, "message": text})
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.regression
def test_first_round_is_system_plus_current_user(client, engine):
    """第 1 轮无历史：messages == [system, 当前 user]。"""
    _say(client, "ctx_a", "第一问")
    last = engine.calls[-1]

    assert _roles(last) == ["system", "user"], _roles(last)
    assert len(_users(last)) == 1
    assert last[0]["role"] == "system"
    assert last[-1] == {"role": "user", "content": "第一问"}


@pytest.mark.regression
def test_round_six_is_window_boundary(client, engine):
    """窗口边界（第 6 轮）：保留最近 MAX_TURNS 个 user（q2..q6）。"""
    backend.reset_store()
    engine.calls.clear()
    sid = "ctx_boundary"
    for i in range(1, 7):  # 连问 6 轮
        _say(client, sid, f"q{i}")

    last = engine.calls[-1]  # 第 6 轮送入 LLM 的序列
    users = _users(last)

    # user 条数 == min(累计轮数 n=6, MAX_TURNS=5) == 5
    assert len(users) == MAX_TURNS, f"user 数应为 {MAX_TURNS}，实际 {len(users)}"
    assert last[0]["role"] == "system", "system 必须在首位"
    # 关键断言：第 6 轮 system 不仅在位，且内容里必须仍带着本轮检索到的资料串——
    # 专门覆盖『第 6 轮 system 在、但资料被丢』的场景（旧实现 [-10:] 正是只丢 system
    # 内容、把资料连同约束一起挤掉，让 RAG 在第 6 轮退化）。
    assert "检索到的参考内容" in last[0]["content"], \
        f"第 6 轮 system 内容必须包含本轮检索到的资料串，actual={last[0]['content'][:60]!r}"
    # 资料串带 [编号](来源) 格式，便于引用校验
    assert "(test_doc.txt)" in last[0]["content"], "第 6 轮 system 必须含 (来源) 标注"
    # 「不得编造」约束在第 6 轮仍生效（P1-9）
    assert "不得编造" in last[0]["content"], "第 6 轮 system 必须保留不得编造约束"
    # 起点恒为 user（不是孤立 assistant）
    assert last[1]["role"] == "user", f"切片起点应为 user，实际 {last[1]['role']}"
    assert last[1]["content"] == "q2", f"起点应为 q2，实际 {last[1]['content']}"
    assert last[-1]["content"] == "q6", "当前问题必须在末尾"
    assert _user_contents(last) == ["q2", "q3", "q4", "q5", "q6"], _user_contents(last)


@pytest.mark.regression
def test_window_stays_stable_after_overflow(client, engine):
    """窗口稳定：连续多轮后 user 数恒为 min(n, MAX_TURNS)，永不再增长，
    且起点恒为 user、system 恒在首位。"""
    backend.reset_store()
    engine.calls.clear()
    sid = "ctx_stable"
    for i in range(1, 10):
        _say(client, sid, f"m{i}")

    for turn, messages in enumerate(engine.calls, start=1):
        assert messages[0]["role"] == "system", f"第{turn}轮 system 必须在首位"
        expected = min(turn, MAX_TURNS)
        n_user = len(_users(messages))
        assert n_user == expected, f"第{turn}轮 user 数应为 {expected}，实际 {n_user}"
        assert messages[1]["role"] == "user", "切片起点必须 user（恒成立）"


@pytest.mark.regression
def test_llm_error_rolls_back_current_user(client, engine):
    """异常路径：call_llm 抛异常时回滚刚 append 的当前 user，
    避免下一轮历史出现两条连续 user。"""
    backend.reset_store()
    engine.calls.clear()
    sid = "ctx_rollback"

    real = backend.call_llm
    fail_next = {"flag": False}

    def flaky_llm(messages, **k):
        engine.calls.append(list(messages))
        if fail_next["flag"]:
            raise RuntimeError("LLM 异常")
        return "ok"

    backend.call_llm = flaky_llm
    try:
        # 第 1 轮成功
        _say(client, sid, "r1")
        # 第 2 轮 LLM 抛异常
        fail_next["flag"] = True
        resp = client.post("/chat", json={"session_id": sid, "message": "r2"})
        assert resp.status_code == 500, resp.status_code
        # 回滚后：r2 的 user 被弹出，历史应为 [u1,a1]
        hist = backend.sessions[sid]
        assert _roles(hist) == ["user", "assistant"], _roles(hist)
        # 第 3 轮正常：历史未被 r2 污染，仍成对
        fail_next["flag"] = False
        _say(client, sid, "r3")
        assert _roles(backend.sessions[sid]) == ["user", "assistant", "user", "assistant"], \
            f"第3轮后应成对，实际 {_roles(backend.sessions[sid])}"
    finally:
        backend.call_llm = real
