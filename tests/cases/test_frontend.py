"""静态断言：前端引用卡片文本里不再渲染 score，但 index / filename / chunk_no 必须保留。"""

from pathlib import Path

HTML = Path(__file__).resolve().parents[2] / "frontend.html"


def _html_text() -> str:
    return HTML.read_text(encoding="utf-8")


def test_no_score_rendering():
    """引用卡片不再渲染 c.score（防回退）。"""
    assert "c.score" not in _html_text()


def test_index_kept():
    """c.index 只出现一次"""
    assert _html_text().count("c.index") == 1


def test_filename_kept():
    assert "c.filename" in _html_text()


def test_chunk_no_kept():
    assert "c.chunk_no" in _html_text()


# ---- 前端展示总耗时：只展示 total，引用卡片区不允许透出诊断量 ----

def test_total_ms_displayed_in_html():
    """T1：页面里有 timing.total_ms 的读取/拼接。"""
    assert "timing.total_ms" in _html_text()


def test_total_cost_label_present():
    """T2：toFixed(1) 只出现一次。"""
    assert _html_text().count("toFixed(1)") == 1


def test_timing_passed_into_render():
    """T3：appendMessage 收到 data.timing，证明响应里的 timing 传进了渲染函数。"""
    assert "data.timing" in _html_text()


# ---- 前端切流式：/chat/stream 端点 + 流式读取痕迹 ----

def test_stream_endpoint_in_source():
    """S1：源码引用 /chat/stream（前端改为打流式端点）。"""
    assert "/chat/stream" in _html_text()


def test_stream_reader_trace():
    """S2：源码里有流式读取痕迹。"""
    assert ("getReader" in _html_text()) or ("ReadableStream" in _html_text())


# ---- 前端 done 兜底：拒答路径正文来自 done.reply ----

def test_done_branch_reads_reply():
    """R1：done 分支里必须读取 data.reply（拒答路径正文的兜底来源）。"""
    assert "data.reply" in _html_text()

def test_done_fallback_uses_received_delta_flag():
    """done 兜底写正文按 receivedDelta 判据，不得再按气泡内容判空。"""
    html = _html_text()
    assert "state.receivedDelta = true" in html
    assert "!state.receivedDelta" in html
    assert 'innerText.trim() === ""' not in html   # 防回退
