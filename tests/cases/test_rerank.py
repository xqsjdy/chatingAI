# rerank 层纯函数测试：不加载真实 bge-reranker 模型，不联网。

import os

import pytest

import rerank


@pytest.fixture
def rerank_pure(monkeypatch):
    """关掉 RERANK_DISABLED，注入假分数源，走真实 rerank 逻辑"""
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
    # 每个块 content 里嵌一个目标数字，返回它 /10 作为重排分（确定性）。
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
    # 若 rerank 错误地尝试加载模型，rerank_pure 注入的 get_encoder 会 raise


@pytest.mark.regression
def test_fewer_candidates_than_top_n_returns_all(rerank_pure):
    """候选 2 条 < top_n=5 -> 全部返回"""
    chunks = [_mk("第4条"), _mk("第2条")]
    out = rerank.rerank("query", chunks, top_n=5)
    assert len(out) == 2, f"候选不足应全回，实际 {len(out)}"


@pytest.mark.regression
def test_model_dir_from_env(monkeypatch):
    """设了 RERANK_MODEL_DIR 时，解析结果等于该变量值。"""
    monkeypatch.setenv("RERANK_MODEL_DIR", r"D:\custom\bge-reranker-base")
    assert rerank.resolve_model_dir() == r"D:\custom\bge-reranker-base", \
        "应优先取环境变量指定路径"


@pytest.mark.regression
def test_model_dir_defaults_to_project_models(monkeypatch):
    """未设 RERANK_MODEL_DIR 时，默认取项目根下 models/bge-reranker-base。"""
    monkeypatch.delenv("RERANK_MODEL_DIR", raising=False)
    got = rerank.resolve_model_dir()

    # 结构断言，不依赖本机磁盘状态（CI 没拉模型也必须绿）：
    #   1) 落在 project_root/models/bge-reranker-base（以项目根为锚，不依赖 CWD）；
    #   2) 从返回值向上逐级，必有一个含 backend.py 的项目根——旧实现算到
    #      E:\models\... 时向上找不到 backend.py，会红；不数 dirname 层数、
    #      不重算期望值做相等比较，只断言“能找到含 backend.py 的祖先”。
    #      存在性由下方单独用例用 skipif 按目录判，这里一概不碰磁盘。
    def _upward_find_marker(start, marker):
        d = start
        while True:
            if os.path.lexists(os.path.join(d, marker)):
                return d
            parent = os.path.dirname(d)
            if parent == d:  # 到磁盘根仍未命中
                return None
            d = parent

    assert got.endswith(os.path.join("models", "bge-reranker-base")), \
        f"默认应落在 models/bge-reranker-base 下，实际 {got!r}"
    root = _upward_find_marker(os.path.dirname(got), "backend.py")
    assert root is not None, \
        f"从返回值向上未找到含 backend.py 的项目根（当前返回值 {got!r}）"


@pytest.mark.regression
def test_model_dir_exists_on_disk():
    """模型目录存在性：本机已下载重排模型才真正断言，否则 skip。

    结构断言不论环境都绿；这条单独按"目录是否存在"判跳，本地与 CI 一视同仁，
    不按 CI 环境猜——本机有 models/ 就走断言，没有就跳过存在性验证。
    不用 e2e 标记（e2e 在 CI 被 deselect，看不出这条在测什么）。
    """
    got = rerank.resolve_model_dir()
    if not os.path.isdir(got):
        pytest.skip("本机未下载重排模型，跳过存在性检查")
    assert os.path.isdir(got), f"解析出的模型目录必须真实存在，实际 {got!r}"


@pytest.mark.regression
def test_rerank_disabled_is_identity(rerank_identity):
    """RERANK_DISABLED=True -> 恒等：原序截断到 top_n"""
    chunks = [_mk("第9条"), _mk("第2条"), _mk("第7条")]
    out = rerank.rerank("query", chunks, top_n=2)
    # 恒等 = 保持原顺序，只截断
    assert [c["content"] for c in out] == ["第9条", "第2条"], \
        f"恒等应原序截断，实际 {[c['content'] for c in out]}"
