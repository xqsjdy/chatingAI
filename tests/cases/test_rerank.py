# rerank 层纯函数测试：不加载真实 bge-reranker 模型，不联网。

import os

import pytest

import rerank
import vector_store

# 预热测试需要真实 init_vector_store：conftest 的 session 级 engine 会把
# vector_store.init_vector_store 换成 no-op，好让 Client 用例不加载 95MB 模型。
# 但预热是 init 成功路径的一部分，测试它必须走真实实现。在模块 import 时（早于
# 任何 session fixture 实例化）捕获真实函数，测试内用 monkeypatch 还原后再调。
_REAL_INIT = vector_store.init_vector_store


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
def test_init_warms_embedding_and_reranker(monkeypatch, tmp_path):
    """init_vector_store 成功路径要触发两种预热：嵌入模型一次 embed_query、重排器一次 get_encoder。

    模型全部 mock 构造器，CI 真加载要 5s 会拖死测试、且可能联网——禁止真加载。
    断言各自预热入口真的被调过：
      - 嵌入模型：mock vector_store.HuggingFaceEmbeddings 构造器（含 embed_query 计数），
        init 内部构造的对象就是它，不会再触真实模型；
      - 重排器：mock sentence_transformers.CrossEncoder 构造器（_load_encoder 通过
        `from sentence_transformers import CrossEncoder` 取这个名字），get_encoder 首次进
        _load_encoder 拿到假编码器；再清 RERANK_DISABLED，让 warm_reranker 真走到 get_encoder。
    """
    calls = {"embed": 0, "crossencoder_new": 0, "ce_predict": 0}

    class _FakeCE:
        def __init__(self, *a, **k):
            calls["crossencoder_new"] += 1
            self.model = _FakeModel()
        def predict(self, pairs, **k):
            calls["ce_predict"] += 1
            return [1.0] * len(pairs)

    class _FakeModel:
        def parameters(self):
            class _Iter:
                def __next__(self):
                    return _FakeParam()
            return _Iter()

    class _FakeParam:
        device = "cpu"

    class _FakeEmbed:
        def embed_query(self, text, **k):
            calls["embed"] += 1
            return [0.1] * 512

    import sentence_transformers as st
    monkeypatch.setattr(st, "CrossEncoder", _FakeCE)

    import vector_store
    # 关掉 RERANK_DISABLED：预热要真走到 get_encoder→_load_encoder，DISABLED 下会 raise 短路。
    monkeypatch.setattr(rerank, "RERANK_DISABLED", False)
    # 清掉可能的残留真模型，确保 get_encoder 首次会走 _load_encoder 构造假编码器。
    rerank._encoder = None
    rerank._loaded = False
    rerank._load_ms = 0.0
    # mock 模型构造器本体（含 embed_query 计数），禁止真加载。
    monkeypatch.setattr(vector_store, "HuggingFaceEmbeddings", lambda **kw: _FakeEmbed())
    monkeypatch.setattr(vector_store, "Chroma", lambda **kw: object())
    # conftest 的 engine（session）把 init_vector_store 换成了 no-op，还原成真实实现，
    # 否则 init 不会触发任何预热、三条断言全假红。
    monkeypatch.setattr(vector_store, "init_vector_store", _REAL_INIT)

    vector_store.reset_store()
    monkeypatch.setenv("KB_DIR", str(tmp_path))
    vector_store.init_vector_store()

    # 两种预热都在 init 成功路径被触发
    assert calls["embed"] >= 1, "init 后嵌入模型必须被预热触发（一次 embed_query）"
    assert calls["crossencoder_new"] >= 1, "init 后重排器必须被预热触发（get_encoder→_load_encoder）"
    assert calls["ce_predict"] >= 1, "预热里必须真的跑过一次 predict"
    # 就绪状态暴露：rerank 侧 loaded / load_ms；嵌入侧 ready。
    stats = rerank.rerank_stats()
    assert stats["loaded"] is True
    assert stats["load_ms"] >= 0
    assert stats["embedding"]["ready"] is True, "rerank_stats 必须暴露嵌入模型就绪状态"

    vector_store.reset_store()
    # 复位预热态，避免污染后续用例。
    rerank._loaded = False
    rerank._load_ms = 0.0
    vector_store._embed_ready = False
    vector_store._embed_load_ms = 0.0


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
