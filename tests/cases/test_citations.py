"""纯函数单测：引用角标解析与 citations 构造。

不依赖模型、向量库、mock —— 全部用假字符串，离线确定性断言。
覆盖 parse_citation_indices 的边界 + build_citations 的 snippet 截断。
"""
from backend import build_citations, parse_citation_indices


# ---- parse_citation_indices ----

def test_no_marker_returns_empty():
    assert parse_citation_indices("这是一句没有角标的回答。", 3) == []


def test_single_halfwidth_bracket():
    assert parse_citation_indices("水星计划由NASA主持[1]，目标是载人绕地。", 3) == [1]


def test_fullwidth_brackets():
    # 【1】全角括号也应被识别为同一个引用标记
    assert parse_citation_indices("该结论来自【1】号资料。", 3) == [1]


def test_duplicate_markers_dedup():
    assert parse_citation_indices("[1] 提到立项，[1] 又提到发射。", 3) == [1]


def test_out_of_order_sorted_asc():
    assert parse_citation_indices("先引[3]，再提[1]。", 3) == [1, 3]


def test_out_of_range_index_dropped():
    # 只有 3 条资料，[7] 越界 → 丢弃 → []
    assert parse_citation_indices("这个说法来自[7]。", 3) == []


def test_zero_index_dropped():
    assert parse_citation_indices("编号[0]不合法。", 3) == []


def test_bare_number_not_confused():
    # "2024年" 没有方括号，不误判为引用编号
    assert parse_citation_indices("成果产出于2024年，发布于次年。", 3) == []


def test_empty_string_returns_empty():
    assert parse_citation_indices("", 3) == []


def test_comma_list_parsed():
    # 新解析器支持 [1,2]，旧入口也应采纳（向后兼容增强，语义：均有效且升序）
    assert parse_citation_indices("用到[1,2]。", 3) == [1, 2]


def test_out_of_range_dedup_asc():
    # 越界编号去重升序（防回归项 2）
    assert parse_citation_indices("[99][0][99][1]。", 3) == [1]


# ---- build_citations ----

def test_build_citations_snippet_truncation():
    # content 130 字 → snippet 截到 120 字 + "…"，score 保留 4 位
    content = "长" * 130
    retrieved = [{
        "content": content,
        "source": "report.txt",
        "chunk_no": 1,
        "score": 0.8123456,
    }]
    citations = build_citations("结论见[1]。", retrieved)
    assert len(citations) == 1
    c = citations[0]
    assert c["index"] == 1
    assert c["filename"] == "report.txt"
    assert c["chunk_no"] == 1
    assert c["score"] == 0.8123
    assert c["snippet"] == ("长" * 120) + "…"


def test_build_citations_empty_retrieved_returns_empty():
    # retrieved 为空 → 直接返回 []，即使回答里有角标
    assert build_citations("见[1]。", []) == []
