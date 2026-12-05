"""rerank 层纯函数测试：不加载真实 bge-reranker 模型，不联网。

rerank.rerank(query, chunks, top_n) 的真实重排依赖 compute_scores 注入假分数来测
截断 / 重排顺序 / 空候选 / 候选数不足 —— 这些都是确定性纯逻辑，不需要 1.1GB 模型。

conftest 在 import 阶段已设 RERANK_DISABLED=1（CI/测试默认恒等，绝不下载模型）。
本文件用 monkeypatch 注入假 compute_scores / 假 get_encoder 并临时关掉
RERANK_DISABLED，走真实 rerank 逻辑但分数是脚本编写的——函数级作用域，
不影响别处，也不触模型。get_encoder 被换成一个一调就 raise 的守卫：若 rerank
意外去加载真模型，用例立刻失败。这不只是测试，还是"禁止静默降级/静默加载"的守门。
"""
import pytest

import rerank


@pytest.fixture
def rerank_pure(monkeypatch):
    """关掉 RERANK_DISABLED，注入假分数源，走真实 rerank 逻辑但绝不碰模型。"""
    monkeypatch.setattr(rerank, "RERANK_DISABLED", False)
    monkeypatch.setattr(rerank, "compute_scores", _fake_scores)
    monkeypatch.setattr(rerank, "get_encoder",
                        lambda: (_ for _ in ()).throw(
                            RuntimeError("纯函数测试不应加载真实 reranker 模型")))
    monkeypatch.setattr(rerank, "_encoder", None)
    return rerank


@pytest.fixture
def rerank_identity(monkeypatch):
    """保持 RERANK_DISABLED=True（恒等），并把 get_encoder 换成会 raise 的守卫。"""
    monkeypatch.setattr(rerank, "RERANK_DISABLED", True)
    monkeypatch.setattr(rerank, "get_encoder",
                        lambda: (_ for _ in ()).throw(
                            RuntimeError("恒等路径不应加载 reranker 模型")))
    return rerank


def _fake_scores(query, chunks):
    """每个块 content 里嵌一个目标数字，返回它 /10 作为重排分（确定性）。

    例如 content 含 'X 第9条' -> 0.9，'第3条' -> 0.3。分越大重排后越靠前。
    不存在的块按 0 处理。
    """
    out = []
    for c in chunks:
        v = 0
        for ch in c["content"]:
            if ch.isdigit():
                v = max(v, int(ch))
        out.append(float(v) / 10.0)
    return out


def _mk(text, chunk_no=1):
    """构造四字段 dict；score 是向量相似度，重排层必须原样保留不被替换。"""
    return {"content": text, "source": "x.txt", "chunk_no": chunk_no, "score": 0.42}


@pytest.mark.regression
def test_top_n_truncation(rerank_pure):
    """候选 5 条，top_n=3 -> 只回 3 条，且取的是重排分最高的 3 条。"""
    chunks = [_mk("第1条"), _mk("第9条"), _mk("第5条"), _mk("第8条"), _mk("第2条")]
    out = rerank.rerank("query", chunks, top_n=3)
    assert len(out) == 3, f"应截断到 3 条，实际 {len(out)}"
    # 重排分最高的是 9、8、5 -> 内容含对应数字
    def _digit(s):
        return max(int(ch) for ch in s if ch.isdigit())
    tops = [c["content"] for c in out]
    assert {_digit(s) for s in tops} == {9, 8, 5}, f"应取最高3条，实际 {tops}"


@pytest.mark.regression
def test_shuffled_candidates_reordered_desc(rerank_pure):
    """候选顺序被打乱（非重排分序），输出必须按重排分降序。"""
    # 传入顺序故意打乱：第5条在前，第9条在后
    chunks = [_mk("第5条"), _mk("第1条"), _mk("第9条")]
    out = rerank.rerank("query", chunks, top_n=3)
    assert [c["content"] for c in out] == ["第9条", "第5条", "第1条"], \
        f"应重排为 9>5>1，实际 {[c['content'] for c in out]}"


@pytest.mark.regression
def test_empty_candidates_returns_empty(rerank_pure):
    """候选为空 -> 返回空列表，不抛，不触模型（get_encoder 守卫会 raise 被证明不触发）。"""
    out = rerank.rerank("query", [], top_n=3)
    assert out == [], "空候选必须返回空列表"
    # 若 rerank 错误地尝试加载模型，rerank_pure 注入的 get_encoder 会 raise -> 本行不会到


@pytest.mark.regression
def test_fewer_candidates_than_top_n_returns_all(rerank_pure):
    """候选 2 条 < top_n=5 -> 全部返回，不去凑数。"""
    chunks = [_mk("第4条"), _mk("第2条")]
    out = rerank.rerank("query", chunks, top_n=5)
    assert len(out) == 2, f"候选不足应全回，实际 {len(out)}"


@pytest.mark.regression
def test_rerank_disabled_is_identity(rerank_identity):
    """RERANK_DISABLED=True -> 恒等：原序截断到 top_n，不调 compute_scores，不碰模型。"""
    chunks = [_mk("第9条"), _mk("第2条"), _mk("第7条")]
    out = rerank.rerank("query", chunks, top_n=2)
    # 恒等 = 保持原顺序，只截断
    assert [c["content"] for c in out] == ["第9条", "第2条"], \
        f"恒等应原序截断，实际 {[c['content'] for c in out]}"
