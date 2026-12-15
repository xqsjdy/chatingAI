"""
上传命名语义用例（离线）：source 归一化的身份/展示分离、同名覆盖、坏 PDF 业务错误。

与 tests/test_upload_fake.py（旧集成，请求真实 server）不同，本文件走 conftest 的
ASGI client + 注入 fake store，只在内存观察 add_document 写入的 metadata，不联网。

三类用例（均为确定性断言，可参与 gate）：
  1) [TXT] "报告.TXT" 上传：只验命名归一化（metadata.source=="报告.txt"、全库无 tmp），
     **不耦 PDF 解析**——变异 2（source 用 basename）与变异 2b（normalize 恒等）的红目标。
  2) [合法 PDF] "报告.PDF" 上传：用 tests/test_files/rag_legal.pdf（reportlab 画的一页带文字）
     断言 200 + source=="报告.pdf" + 切块中含已知文本。
  3) [坏 PDF] 上传 0 字节 tests/test_files/test_doc.pdf：断言 422（业务错误），**不是 500**。
"""

import os

import pytest

import vector_store
import backend

KNOWN = "RAG（检索增强生成）是一种结合信息检索与大语言模型的技术，让AI基于特定知识库回答问题。"
# 上溯 2 层到 tests/，再进 test_files/
_TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG_LEGAL_PDF = os.path.join(_TESTS_DIR, "test_files", "rag_legal.pdf")
EMPTY_PDF = os.path.join(_TESTS_DIR, "test_files", "test_doc.pdf")


def wait_until_ready(client, task_id, timeout=30.0):
    """轮询 GET /tasks/{task_id} 直到 status in (ready, failed)。上传由 B 阶段异步处理。"""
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


def _make_rec_store(seen):
    """极简记录型 store：观察 add_document 写入的 metadata.source 与 delete。"""
    class _RecStore:
        def add_texts(self, texts, ids=None, metadatas=None, **k):
            seen["adds"] += 1
            seen["last_texts"] = list(texts or [])
            for m in (metadatas or []):
                seen["sources"].add(m.get("source"))

        def get(self, where=None, include=None, **k):
            return {"ids": []}

        def delete(self, ids=None, **k):
            seen["deletes"] += 1

    return _RecStore()


@pytest.mark.smoke
def test_upload_txt_normalizes_source_name(client, monkeypatch):
    """[TXT] 命名归一化，不耦 PDF 解析：

    上传 "报告.TXT"（text/plain，无需 PDF 解析），断言：
      - metadata.source == "报告.txt"（NFC+lower 单点归一化）；
      - 全库无 tmp 前缀 source（临时路径名不得泄漏成文档身份）；
      - 响应 name == 原名 "报告.TXT"、normalized_name == 规范名 "报告.txt"。

    变异 2：backend /upload 用 basename(temp_path) 当 source → 记录成 tmpXXXX → 此处红。
    变异 2b：normalize_source 改恒等 → "报告.TXT" 原样入库（≠"报告.txt"）→ 此处红。
    """
    seen = {"adds": 0, "deletes": 0, "sources": set(), "last_texts": []}
    fake = _make_rec_store(seen)
    monkeypatch.setattr(vector_store, "_store", fake)
    monkeypatch.setattr(vector_store, "get_store", lambda: fake)

    resp = client.post(
        "/upload",
        files={"file": ("报告.TXT",
                        "这是一段 txt 正文，用于验证命名归一化不依赖 PDF 解析。".encode("utf-8"),
                        "text/plain")},
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    task_id = body["task_id"]
    wait_until_ready(client, task_id)
    task = client.get(f"/tasks/{task_id}").json()

    assert seen["adds"] >= 1, "add_document 必须真实被 /upload 触发"

    # 变异 2b（normalize 恒等）→ "报告.TXT" 入库 → 红
    assert seen["sources"] == {"报告.txt"}, \
        f"入库 source 应为规范名 报告.txt，实际 {seen['sources']!r}"
    # 变异 2（basename(tmp) 当 source）→ tmpXXXX 入库 → 红
    assert not any(s.startswith("tmp") for s in seen["sources"]), \
        f"全库不得有 tmp 前缀 source，实际 {seen['sources']!r}"

    # 身份/展示分离
    assert task["filename"] == "报告.TXT", f"filename 应为原名 报告.TXT，实际 {task['filename']!r}"
    assert task["normalized_name"] == "报告.txt", \
        f"normalized_name 应为 报告.txt，实际 {task['normalized_name']!r}"

    # 首传：无旧块，不触发 delete
    assert task["removed_old"] == 0, f"首传 removed_old 应为 0，实际 {task['removed_old']}"
    assert seen["deletes"] == 0, "首传不应触发 delete"


@pytest.mark.smoke
def test_upload_legal_pdf_with_known_text(client, monkeypatch):
    """[合法 PDF] 上传带文字的 PDF：200 + source==规范名 + 切块含已知文本。

    用 tests/test_files/rag_legal.pdf（reportlab 画的一页 A4，内容含 KNOWN 语句），
    确保 PdfReader 能解析（不会因空白页/整篇为空被 422 判掉），从而真正测到
    "/upload → add_document → 切块 → 入库" 的 PDF 完整路径。
    """
    import os as _os
    assert _os.path.exists(RAG_LEGAL_PDF), f"缺少合法 PDF: {RAG_LEGAL_PDF}"

    seen = {"adds": 0, "deletes": 0, "sources": set(), "last_texts": []}
    fake = _make_rec_store(seen)
    monkeypatch.setattr(vector_store, "_store", fake)
    monkeypatch.setattr(vector_store, "get_store", lambda: fake)

    with open(RAG_LEGAL_PDF, "rb") as f:
        pdf_bytes = f.read()

    resp = client.post(
        "/upload",
        files={"file": ("报告.PDF", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 202, f"合法 PDF 应 202（实际 {resp.status_code}: {resp.text}"
    body = resp.json()
    task_id = body["task_id"]
    wait_until_ready(client, task_id)
    task = client.get(f"/tasks/{task_id}").json()

    # 归一化身份：source == 报告.pdf
    assert seen["sources"] == {"报告.pdf"}, f"合法 PDF 入库 source 应为 报告.pdf，实际 {seen['sources']!r}"
    assert not any(s.startswith("tmp") for s in seen["sources"]), \
        f"全库不得有 tmp 前缀 source，实际 {seen['sources']!r}"
    # 响应身份/展示分离
    assert task["filename"] == "报告.PDF", f"filename 应为 报告.PDF，实际 {task['filename']!r}"
    assert task["normalized_name"] == "报告.pdf", \
        f"normalized_name 应为 报告.pdf，实际 {task['normalized_name']!r}"

    # 切块含已知文本（PDF 内容真实被解析并入库）
    joined = "\n".join(t for t in seen["last_texts"])
    assert KNOWN in joined, f"切块必须含 KNOWN 文本（PDF 解析/入库失败），实际前 60 字: {joined[:60]!r}"


@pytest.mark.smoke
def test_upload_bad_pdf_returns_422_not_500(client, monkeypatch):
    """[坏 PDF] 0 字节 PDF 上传 → 422（业务错误），**禁止 500**。

    tests/test_files/test_doc.pdf 是 0 字节空文件：pypdf 抛 EmptyFileError，
    必须被转成 ValueError（→ /upload 判 422），而不是泄到 except Exception 变 500。
    """
    import os as _os
    assert _os.path.exists(EMPTY_PDF), f"缺少空 PDF: {EMPTY_PDF}"
    with open(EMPTY_PDF, "rb") as f:
        empty_bytes = f.read()
    assert len(empty_bytes) == 0, f"test_doc.pdf 应为 0 字节空文件，实际 {len(empty_bytes)}"

    # 注入 fake store：坏 PDF 在 add_document 的 PdfReader 阶段就被转 ValueError → 422，
    # **不会走到 get_store 的 add_texts**；但前置断言 get_store 注入生效，
    # 保证 500 的 VectorStoreNotReady 绝不是“patch 没上”造成的假象。
    seen = {"adds": 0, "deletes": 0, "sources": set(), "last_texts": []}
    fake = _make_rec_store(seen)
    monkeypatch.setattr(vector_store, "_store", fake)
    monkeypatch.setattr(vector_store, "get_store", lambda: fake)
    assert vector_store.get_store() is fake, "get_store 注入必须生效"
    assert vector_store._store is fake, "_store 注入必须生效"

    resp = client.post(
        "/upload",
        files={"file": ("报告.PDF", empty_bytes, "application/pdf")},
    )
    # 空/坏 PDF 是业务错误 → 422；绝不允许 500
    assert resp.status_code == 422, \
        f"空 PDF 应返回 422（业务错误），实际 {resp.status_code}: {resp.text!r}"
    assert isinstance(resp.json(), dict) and "detail" in resp.json(), "422 响应需带 detail"


@pytest.mark.smoke
def test_admission_below_cap_allows(client):
    """准入判定（纯函数）：占用 < 上限 → 放行，不经过网络。"""
    from backend import admission_allowed, MAX_BUSY_UPLOADS

    assert admission_allowed(0, MAX_BUSY_UPLOADS) is True
    assert admission_allowed(MAX_BUSY_UPLOADS - 1, MAX_BUSY_UPLOADS) is True


@pytest.mark.smoke
def test_admission_at_cap_rejects(client):
    """准入判定（纯函数）：占用 == 上限 → 拒绝，不经过网络。"""
    from backend import admission_allowed, MAX_BUSY_UPLOADS

    assert admission_allowed(MAX_BUSY_UPLOADS, MAX_BUSY_UPLOADS) is False
    assert admission_allowed(MAX_BUSY_UPLOADS + 1, MAX_BUSY_UPLOADS) is False


@pytest.mark.smoke
def test_upload_rejected_no_file_left(client, tmp_path, monkeypatch):
    """拒绝路径副作用：构造一次拒绝，断言上传目录没有新增文件。

    占坑数打满到上限后走 /upload（走真实落盘 + 准入判定 + 拒绝），
    若拒绝时没删刚落盘的 dest_path，tmp_path 里就会多出一个文件。
    """
    # 预置 5 个 busy 任务，把占坑数打到上限
    now = "2026-01-01T00:00:00"
    for i in range(5):
        tid = f"seed-busy-{i}"
        task = {
            "task_id": tid,
            "status": "pending",  # busy 状态，占一个坑
            "filename": f"f{i}.txt",
            "normalized_name": f"f{i}.txt",
            "path": str(tmp_path / f"{tid}.txt"),
            "file_type": "txt",
            "created_at": now,
            "updated_at": now,
            "error": None,
        }
        backend.TASKS[tid] = task
    try:
        monkeypatch.setattr(backend, "UPLOAD_DIR", tmp_path)
        before = set(tmp_path.iterdir())
        resp = client.post(
            "/upload",
            files={"file": ("要拒绝.txt", "这里是正文".encode("utf-8"), "text/plain")},
        )
        assert resp.status_code == 429, resp.text
        assert resp.headers.get("retry-after") == "5"
        after = set(tmp_path.iterdir())
        assert after == before, f"拒绝后上传目录不应新增文件: {after - before}"
    finally:
        for i in range(5):
            backend.TASKS.pop(f"seed-busy-{i}", None)
