"""廉价离线条目：验证 system 拼接、未找到分支、阈值过滤三处确定性行为。"""

import os
import math

import pytest

import backend
import vector_store
import run_eval


def wait_until_ready(client, task_id, timeout=30.0):
    """轮询 GET /tasks/{task_id} 直到 status in (ready, failed)。"""
    import time as _time

    started = _time.time()
    resp = None
    status = None
    while _time.time() - started < timeout:
        resp = client.get(f"/tasks/{task_id}")
        body = resp.json()
        status = body.get("status")
        if status in ("ready", "failed"):
            break
        _time.sleep(0.05)
    if status not in ("ready", "failed"):
        raise AssertionError(
            f"wait_until_ready 超时（{timeout}s），最后一次响应: {resp.text if resp is not None else '无响应'}")
    if status == "failed":
        raise AssertionError(f"任务失败(failed): {body.get('error')}")


@pytest.mark.smoke
def test_system_contains_retrieved_source(client, engine):
    """检索命中：system 首轮重建时，必须包含 mock 检索回来的资料串 + [编号](来源) 格式。"""
    engine.calls.clear()
    backend.reset_store()
    resp = client.post("/chat", json={"session_id": "asm_a", "message": "什么是RAG？"})
    assert resp.status_code == 200, resp.text

    sys_msg = engine.calls[-1][0]
    assert sys_msg["role"] == "system"
    content = sys_msg["content"]
    # 资料串（mock search 返回的固定内容）必须出现在 system 里 → 证明拼接生效
    assert "检索到的参考内容。" in content, "system 必须包含检索到的资料内容"
    # [编号](来源) 格式
    assert "(test_doc.txt)" in content, "system 必须带 (来源) 标注，便于引用校验"
    assert "不得编造" in content, "system 必须带不得编造约束"


@pytest.mark.smoke
def test_retrieval_empty_stream_refuses(monkeypatch):
    """空检索 × 流式：/chat/stream 拒答 → 只发一个 done（reply=固定话术、refused=true、
    citations 空），不发 delta，不调生成模型。空检索在 _judge_refusal 直接短路拒答，
    不花一次判定。非流式 /chat 侧已有 test_refusal 的对应用例，此处只负责流式链。"""
    import json as _json
    from fastapi.testclient import TestClient
    import answerability as _ans

    backend.sessions.clear()
    llm_calls = []
    monkeypatch.setattr(backend, "call_llm_stream",
                        lambda msgs, timing=None: (llm_calls.append(msgs), iter([]))[1])
    monkeypatch.setattr(backend.vector_store, "search_relevant_chunks",
                        lambda *a, **k: [])

    client = TestClient(backend.app)
    resp = client.post("/chat/stream", json={
        "session_id": "asm_stream_empty", "message": "库里没有的问题"})
    assert resp.status_code == 200, resp.text
    body = resp.text
    assert body.count("event: delta") == 0, "空检索拒答不发 delta"
    assert body.count("event: done") == 1, "空检索拒答只发一个 done"
    assert llm_calls == [], "空检索拒答不调生成模型"

    done = [ln for ln in body.splitlines() if ln.startswith("data: ")][0]
    data = _json.loads(done[len("data: "):])
    assert data["refused"] is True
    assert data["citations"] == []
    assert data["reply"] == _ans.REFUSAL_MESSAGE


@pytest.mark.smoke
def test_low_score_chunk_filtered_by_threshold(monkeypatch):
    """阈值过滤：score < threshold 的块必须从检索结果中剔除（确定性断言）。

    不依赖真实库：直接把 vector_store._store 换成 fake，让 similarity_search_with_score
    返回带原始 distance 的假项（langchain 真实返回正是这个形态），再调真实
    search_relevant_chunks 验证过滤。
    """
    class FakeCollection:
        def similarity_search_with_score(self, query, k=4, **kw):
            # (Document, distance) 形态；cosine 空间 distance∈[0,2]，score=1-distance
            from langchain_core.documents import Document
            return [
                (Document(page_content="高分段 命中内容",
                          metadata={"source": "a.txt", "chunk_index": 0}), 0.2),
                (Document(page_content="低分段 内容",
                          metadata={"source": "b.txt", "chunk_index": 1}), 0.9),
            ]

    monkeypatch.setattr(vector_store, "_store", FakeCollection())
    res = vector_store.search_relevant_chunks("查询", k=3, threshold=0.5)

    # distance 0.2 -> score 0.8 >= 0.5 命中高分项
    scores = [r["score"] for r in res]
    assert len(res) == 1, f"应只剩高分项，实际 {len(res)} 条"
    assert res[0]["content"] == "高分段 命中内容"
    assert res[0]["score"] >= 0.5, f"高分项 score 应 >= 阈值，实际 {res[0]['score']:.3f}"
    assert all(s >= 0.5 for s in scores), "所有返回项 score 必须 >= 阈值"
    # chunk_index 0 起 -> chunk_no 从 1 起
    assert res[0]["chunk_no"] == 1, f"chunk_no 应从 1 起，实际 {res[0]['chunk_no']}"
    # 低分（distance 0.9 -> score 0.1）必须被过滤
    assert "低分段" not in [r["content"] for r in res], "低分块应被阈值过滤"


@pytest.mark.smoke
def test_add_document_first_upload_does_not_call_delete(monkeypatch):
    """差集删除边界一：首次上传（库中无该 source 旧块）时不得调用 vs.delete。

    用假的 add_texts / get / delete 记录调用；首传时 get 返回空 ids，
    stale 为空 -> delete 不应被调用。
    """
    calls = {"add": 0, "get": 0, "delete": 0}

    class FakeStore:
        def add_texts(self, texts, ids=None, metadatas=None, **k):
            calls["add"] += 1
            self._ids = list(ids) if ids else []

        def get(self, where=None, include=None, **k):
            calls["get"] += 1
            # 首传：库里没有该 source 的旧块 -> 返回空 ids
            return {"ids": []} if not getattr(self, "_ids", None) else {"ids": self._ids}

        def delete(self, ids=None, **k):
            calls["delete"] += 1

    monkeypatch.setattr(vector_store, "_store", FakeStore())
    # 写入一个非空临时 txt，观察首传行为
    import tempfile, os as _os
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("这是一段用于首次上传测试的中文正文内容，必须足够长以保证被切块。")
        path = f.name
    try:
        added, removed = vector_store.add_document(path, "txt", source=os.path.basename(path))
    finally:
        _os.remove(path)

    assert added >= 1, f"首传应新增至少 1 块，实际 {added}"
    assert removed == 0, f"首传无旧块可删，removed 应为 0，实际 {removed}"
    assert calls["add"] == 1, "首传应调用一次 add_texts"
    assert calls["delete"] == 0, f"首传（无旧块）不得调用 delete，实际 {calls['delete']} 次"
    assert calls["get"] >= 1, "差集删除需先 get 旧 ids（至少一次）"


@pytest.mark.smoke
def test_add_document_same_id_reupload_is_idempotent(monkeypatch):
    """差集删除边界二：同一内容重传时 id 相同，不得报错，且 removed=0。

    同内容第二次 add：新 ids 与旧 ids 完全一致 -> stale 空 -> 不 delete，不报错。
    fake store 模拟“库里已存在同 id 块”，第二次 add_texts 应正常执行。
    """
    class FakeStore:
        def __init__(self):
            self._stored = {}   # id -> {content, source}
            self.delete_calls = 0

        def add_texts(self, texts, ids=None, metadatas=None, **k):
            if ids is None:
                return
            for tid, t in zip(ids, texts):
                self._stored[tid] = {"content": t, "source": (metadatas or [{}])[ids.index(tid)]["source"]}

        def get(self, where=None, include=None, **k):
            src = where or {}
            match = []
            for tid, v in self._stored.items():
                if v.get("source") == src.get("source"):
                    match.append(tid)
            return {"ids": match}

        def delete(self, ids=None, **k):
            self.delete_calls += 1
            for tid in ids or []:
                self._stored.pop(tid, None)

    fs = FakeStore()
    monkeypatch.setattr(vector_store, "_store", fs)
    import tempfile, os as _os
    content = "同一个源文档的正文，内容完全一致，用于验证幂等重传不会产生重复块且不报错。"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(content)
        path = f.name
    try:
        # 第一次传
        added1, removed1 = vector_store.add_document(path, "txt", source=os.path.basename(path))
        # 第二次传（同内容同文件名）
        added2, removed2 = vector_store.add_document(path, "txt", source=os.path.basename(path))
    finally:
        _os.remove(path)

    # id 稳定：第二次 added2 == added1（同内容幂等，不产生新块/不重复）
    assert added1 == added2, f"同内容重传块数应一致，{added1} vs {added2}"
    assert added1 >= 1
    # 同 id 重复 add 不报错（已执行到此处即证明未抛异常）
    assert removed2 == 0, f"同内容重传 removed 应为 0（无旧块丢失），实际 {removed2}"
    assert fs.delete_calls == 0, f"同 id 全部命中应不触发 delete，实际 {fs.delete_calls} 次"


@pytest.mark.smoke
def test_wilson_clamp_only_guards_float_extremes():
    """wilson clamp 守卫断言：clamp 只能做 ~1e-16 级浮点越界修正。

    规则：clamp 前后差异 >1e-9 视为公式/夹取逻辑错误而报错——
    clamp 不该掩盖真实计算问题（修正量应为浮点尾差量级，而非 pp 级）。
    同时 clamp 后结果必须落在 [0,1]。
    """
    def raw_wilson(success, n, z=1.96):
        """未 clamp 的原始公式"""
        if n == 0:
            return 0.0, 0.0
        p = success / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return centre - margin, centre + margin

    # 覆盖极端（0 与全命中）与非极端（一半），每个都要满足：
    #   (a) clamp 后落在 [0,1]；
    #   (b) clamp 前后差异 <= 1e-9（只修浮点尾差；>1e-9 视为公式错误）。
    for success, n in [(0, 85), (1, 1), (42, 85), (85, 85)]:
        rlo, rhi = raw_wilson(success, n)
        clo, chi = run_eval.wilson_interval(success, n)
        # (a) clamp 后必须在 [0,1]
        assert 0 <= clo <= chi <= 1, f"clamp 结果越界 [{clo},{chi}] @{success}/{n}"
        # (b) clamp 前后差异必须 <=1e-9（远超此即 clamp 掩盖了公式问题）
        dlo, dhi = abs(rlo - clo), abs(rhi - chi)
        assert dlo <= 1e-9 and dhi <= 1e-9, (
            f"clamp 前后差异 >1e-9（公式或夹取出错）@{success}/{n}: raw=[{rlo},{rhi}] clamped=[{clo},{chi}] "
            f"Δlo={dlo:.2e} Δhi={dhi:.2e}"
        )
        # 点估计必须在 clamp 后的区间内
        assert clo <= success / n <= chi

    # 85/85 的原始上界会得到 ~1.0000000000000002（纯浮点），clamp 后应修平到 1.0：
    assert run_eval.wilson_interval(85, 85)[1] == 1.0


class _Fakestore:
    """记录型向量库 fake：真实 add_document 会走这个依赖注入。

    关键：get(where=...) **真的按 where['source'] 过滤**（只返回该 source 的 ids），
    这样 add_document 的差集删除才真正验证了“只删同名”，而不是把库当整体。
    内部按 source 分组存 {source: {id: content}}。
    """

    def __init__(self):
        self._by_source = {}   # {source: {id: content}}
        self.add_calls = 0
        self.delete_calls = []  # 每次 delete 收到的 ids 列表

    def add_texts(self, texts, ids=None, metadatas=None, **k):
        self.add_calls += 1
        ids = ids or []
        metas = metadatas or []
        for i, tid in enumerate(ids):
            src = (metas[i].get("source") if i < len(metas) else None) or "unknown"
            self._by_source.setdefault(src, {})[tid] = texts[i]

    def get(self, ids=None, where=None, include=None, **k):
        # 真过滤：按 where['source'] 返回该 source 的 ids；无 source 则全量
        src = (where or {}).get("source")
        if src:
            return {"ids": list(self._by_source.get(src, {}).keys())}
        out = []
        for m in self._by_source.values():
            out.extend(m.keys())
        return {"ids": out}

    def delete(self, ids=None, **k):
        self.delete_calls.append(list(ids or []))
        for tid in ids or []:
            for m in self._by_source.values():
                m.pop(tid, None)

    def ids_of(self, source):
        return list(self._by_source.get(source, {}).keys())

    def count_of(self, source):
        return len(self._by_source.get(source, {}))


@pytest.mark.smoke
def test_upload_route_wires_add_document_scoped_delete(client, monkeypatch):
    """串联用例 A（首传）：真实路由 + 依赖注入。

    TestClient 是 ASGI 直连（不过网络栈），这里验证的是“真实路由与依赖注入链路”：
    POST /upload -> 真实 add_document 切块 -> fake store 的 get 按 where['source'] 真过滤。
    断言：块数>0、metadata.source==纯 basename（同名覆盖）、首传 removed_old=0、
    空 ids 时不触发 delete。
    """
    fake = _Fakestore()
    monkeypatch.setattr(vector_store, "_store", fake)
    # 让 backend/vector_store 内部真正把 store 解析为 fake（get_store 走 _store）
    monkeypatch.setattr(vector_store, "get_store", lambda: fake)

    resp = client.post(
        "/upload",
        files={"file": ("说明文档.txt",
                        "这是一段用于测试上传串联的中文正文，需足够长以便切分。".encode("utf-8"),
                        "text/plain")},
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    task_id = body["task_id"]
    wait_until_ready(client, task_id)
    task = client.get(f"/tasks/{task_id}").json()
    assert task["added"] >= 1, f"应至少 1 块，实际 {task['added']}"
    assert task["removed_old"] == 0, "首传无旧块，removed_old 应为 0"
    assert task["added"] >= 1 and task["removed_old"] == 0

    # add_document 真实被调用（串联打通），且 metadata.source 纯 basename
    assert fake.add_calls >= 1, "真实 add_document 必须被 /upload 触发"
    src_ids = fake.ids_of("说明文档.txt")
    assert len(src_ids) == task["added"], "fake 里该 source 的块数应等于响应 added"
    # 只断言 source，不测检索质量
    assert fake.count_of("说明文档.txt") == task["added"]
    # 首传空旧 ids -> 不触发 delete
    assert fake.delete_calls == [], "首传不应触发 delete"

    # 用户新增断言：全库 source 集合 == 规范化上传名（单点归一化生效），
    # 且**全库不得有 tmp 开头**的 source（防止随机临时路径名泄漏成 metadata.source）。
    all_srcs = set(fake._by_source.keys())
    expect = {vector_store.normalize_source("说明文档.txt")}
    assert all_srcs == expect, f"全库 source 只应有规范化上传名，实际 {all_srcs!r}"
    assert not any(s.startswith("tmp") for s in all_srcs), \
        f"全库不得有 tmp 开头 source（临时名泄漏），实际 {all_srcs!r}"


@pytest.mark.smoke
def test_upload_new_a_keeps_b_untouched(client, monkeypatch):
    """串联用例 B（反向：只删同名）。

    库里同时有 a.txt 与 b.txt；上传“新内容”的 a.txt 后：
      - a.txt 的旧块被差集删除（removed_old>0）；
      - b.txt 的块数一个不少（get 的 where 真过滤，不会按 source 之外误删）。
    """
    fake = _Fakestore()
    monkeypatch.setattr(vector_store, "_store", fake)
    monkeypatch.setattr(vector_store, "get_store", lambda: fake)

    a_old = ("doc_a 第一处正文。"
             + "doc_a 第二处正文用于撑长切块。doc_a 第三处内容补充。").encode("utf-8")
    b_txt = ("doc_b 独有的正文用来验证不被误删。doc_b 补充更多中文句子以便成块。").encode("utf-8")

    # 先传 a（旧）与 b，两 source 都入库
    for fname, data in [("a.txt", a_old), ("b.txt", b_txt)]:
        r = client.post("/upload", files={"file": (fname, data, "text/plain")})
        assert r.status_code == 202, r.text
        wait_until_ready(client, r.json()["task_id"])
    b_ids_before = fake.ids_of("b.txt")
    assert b_ids_before, "b.txt 应已在库中"
    a_ids_old = fake.ids_of("a.txt")

    # 上传新 a.txt：新内容
    a_new = ("doc_a 全新改版后的正文。doc_a 增加了一段此前没有的内容，切块会变。"
             + " 补充尾句防止与旧块哈希重复。").encode("utf-8")
    r = client.post("/upload", files={"file": ("a.txt", a_new, "text/plain")})
    assert r.status_code == 202, r.text
    body = r.json()
    wait_until_ready(client, body["task_id"])
    task = client.get(f"/tasks/{body['task_id']}").json()

    # 旧 a 的某些块应被移除（removed_old>0 或至少不残留旧 id）
    a_ids_new = fake.ids_of("a.txt")
    stale_of_a = [i for i in a_ids_old if i not in set(a_ids_new)]
    # 只要新 a 与旧 a 内容不同，必然有旧块不再出现（否则说明没替换）
    assert task["removed_old"] == len(stale_of_a), \
        f"removed_old 应等于被删旧块数 {len(stale_of_a)}，实际 {task['removed_old']}"
    # 关键反向断言：b.txt 块数一个不少（名字不同，不得被 a 的上传波及）
    b_ids_after = fake.ids_of("b.txt")
    assert set(b_ids_before) <= set(b_ids_after), "b.txt 不应有任何块被误删"
    assert fake.count_of("b.txt") == len(b_ids_before), "b.txt 块数必须保持不变"
    # a.txt 自身确实完成了替换（新块在、旧块有被删）
    assert len(a_ids_new) >= 1, "新 a.txt 应有块"

    # delete 只能收到 a 的旧 id（差集删除的 remove 列表）
    all_deleted = [tid for batch in fake.delete_calls for tid in batch]
    assert all_deleted, "更新 a 时应触发 delete（旧 a 块被移除）"
    assert set(all_deleted) <= set(a_ids_old), "delete 只能删 a 的旧块，不能含 b 的任何 id"
    assert not (set(all_deleted) & set(b_ids_before)), "绝不能误删 b 的块"


@pytest.mark.smoke
def test_store_empty_chunks_does_not_delete_existing(monkeypatch):
    """空块短路：store_chunks([], source) 不得触发差集删除。

    拆分后若短路不在首位，带空 new_ids 走差集删除会把同 source 的
    全部旧块删掉（数据丢失级回归）。本用例只断言"旧块没被删"这个结果。
    """
    fake = _Fakestore()
    # 预置 source="a.txt" 的 2 个旧块
    fake.add_texts(
        ["旧块一的内容", "旧块二的内容"],
        ids=["old_a1", "old_a2"],
        metadatas=[{"source": "a.txt"}, {"source": "a.txt"}],
    )
    assert fake.count_of("a.txt") == 2, "前置：a.txt 应有 2 个旧块"

    monkeypatch.setattr(vector_store, "_store", fake)

    added, removed = vector_store.store_chunks([], "a.txt")

    assert (added, removed) == (0, 0), f"空块应返回 (0, 0)，实际 ({added}, {removed})"
    assert fake.count_of("a.txt") == 2, "空块不得删掉既有旧块（a.txt 仍应为 2 块）"
