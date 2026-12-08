"""纯函数单测：parse_citations 的诊断结构（新增引用解析增强）。

覆盖规格的测试用例表 + 三条防回归项，全部离线确定性断言，不依赖模型/向量库/mock。
"""
import backend
from backend import CITATION_INDEX_BASE, build_citations, parse_citation_indices, parse_citations


# ---- 测试用例表：语法判定与 diag 结构 ----

def test_single_halfwidth_bracket_diag():
    indices, diag = parse_citations("[1]。", 3)
    assert indices == [1]
    assert diag["parsed"] == 1
    assert diag["out_of_range"] == []
    assert diag["parse_fail_count"] == 0


def test_comma_list():
    indices, diag = parse_citations("[1,2]。", 3)
    assert indices == [1, 2]
    assert diag["parsed"] == 2
    assert diag["parse_fail_count"] == 0


def test_ideographic_separator():
    indices, diag = parse_citations("[1、2]。", 3)
    assert indices == [1, 2]
    assert diag["parsed"] == 2


def test_comma_with_spaces():
    indices, diag = parse_citations("[1, 2]。", 3)
    assert indices == [1, 2]
    assert diag["parsed"] == 2


def test_range_expansion():
    indices, diag = parse_citations("[1-3]。", 3)
    assert indices == [1, 2, 3]
    assert diag["parsed"] == 3


def test_range_two():
    indices, diag = parse_citations("[1-2]。", 3)
    assert indices == [1, 2]
    assert diag["parsed"] == 2


def test_fullwidth_square_brackets():
    indices, diag = parse_citations("［1］。", 3)
    assert indices == [1]
    assert diag["parsed"] == 1


def test_fullwidth_corner_brackets():
    indices, diag = parse_citations("【1】。", 3)
    assert indices == [1]
    assert diag["parsed"] == 1


def test_adjacent_blocks():
    indices, diag = parse_citations("[1,2][3]。", 3)
    assert indices == [1, 2, 3]
    assert diag["parsed"] == 3


def test_zero_with_valid():
    indices, diag = parse_citations("[0,1]。", 3)
    assert indices == [1]
    assert diag["parsed"] == 1
    assert diag["out_of_range"] == [0]


def test_zero_only():
    indices, diag = parse_citations("[0]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["out_of_range"] == [0]


def test_high_index_out_of_range():
    indices, diag = parse_citations("[99]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["out_of_range"] == [99]


def test_wide_range_unparsed():
    indices, diag = parse_citations("[1-99]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["parse_fail_count"] == 1
    assert diag["unparsed"][0]["kind"] == "wide_range"


def test_circled_single():
    indices, diag = parse_citations("[①]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["parse_fail_count"] == 1
    assert diag["unparsed"][0]["kind"] == "circled"


def test_circled_multiple():
    indices, diag = parse_citations("[①②]。", 3)
    assert indices == []
    assert diag["unparsed"][0]["kind"] == "circled"
    assert diag["parse_fail_count"] == 1


def test_labelled():
    indices, diag = parse_citations("[ref 1]。", 3)
    assert indices == []
    assert diag["unparsed"][0]["kind"] == "labelled"
    assert diag["parse_fail_count"] == 1


def test_note_pure_text_ignored():
    indices, diag = parse_citations("[注]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["out_of_range"] == []
    assert diag["parse_fail_count"] == 0


def test_explanation_pure_text_ignored():
    indices, diag = parse_citations("【说明】。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["parse_fail_count"] == 0


def test_bad_range_dangling_hyphen():
    indices, diag = parse_citations("[1-]。", 3)
    assert indices == []
    assert diag["unparsed"][0]["kind"] == "bad_range"
    assert diag["parse_fail_count"] == 1


def test_no_marker_all_zero():
    indices, diag = parse_citations("无引用的一句话。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["out_of_range"] == []
    assert diag["unparsed"] == []
    assert diag["parse_fail_count"] == 0


# ---- 三条防回归 ----

def test_build_citations_indices_param_consistent():
    """传 indices 给 build_citations 与不传时结果完全一致（证明没重复解析出错）。"""
    retrieved = [
        {"content": "甲" * 50, "source": "a.txt", "chunk_no": 1, "score": 0.9},
        {"content": "乙" * 50, "source": "b.txt", "chunk_no": 2, "score": 0.8},
        {"content": "丙" * 50, "source": "c.txt", "chunk_no": 3, "score": 0.7},
    ]
    indices, _ = parse_citations("[1,2]。", 3)
    assert build_citations("[1,2]。", retrieved, indices) == build_citations("[1,2]。", retrieved)
    # 传空 retrieved 时仍是 []，与传 indices 无关
    assert build_citations("[1]。", [], [1]) == build_citations("[1]。", []) == []


def test_out_of_range_dedup_asc():
    """out_of_range 去重升序：[99] 出现两次 → [99] 一次。"""
    indices, diag = parse_citations("[99] 提到 [99]。", 3)
    assert diag["out_of_range"] == [99]
    # 混入多个不同越界数，也去重升序
    _, diag2 = parse_citations("[99][0][99][7]。", 3)
    assert diag2["out_of_range"] == [0, 7, 99]


def test_parse_fail_count_equals_len_unparsed():
    """parse_fail_count 必须严格等于 len(unparsed)。"""
    _, diag = parse_citations("[①][ref 1][1-][1-99]。", 3)
    assert diag["parse_fail_count"] == len(diag["unparsed"])
    assert diag["parse_fail_count"] == 4


# ---- 常量与向后兼容 ----

def test_base_constant_is_one():
    assert CITATION_INDEX_BASE == 1


def test_parse_citation_indices_backward_compat():
    """旧入口签名不变，且结果与原实现语义一致（丢弃越界、去重排序）。"""
    assert parse_citation_indices("[1,2][3]。", 3) == [1, 2, 3]
    assert parse_citation_indices("[7]。", 3) == []
    assert parse_citation_indices("[0]。", 3) == []
    # 新语法的多数字块也被旧入口采纳
    assert parse_citation_indices("[1, 2]。", 3) == [1, 2]


# ---- 边界表：下界有效、上界越界（必须先红，再改实现）----

def test_range_lower_valid_upper_exceeded_span3_max2():
    # [1-3] 配 max_index=2：1、2 有效，3 越界进 out_of_range
    indices, diag = parse_citations("[1-3]。", 2)
    assert indices == [1, 2]
    assert diag["parsed"] == 2
    assert diag["out_of_range"] == [3]


def test_range_lower_valid_upper_exceeded_span2_max1():
    # [1-2] 配 max_index=1：1 有效，2 越界
    indices, diag = parse_citations("[1-2]。", 1)
    assert indices == [1]
    assert diag["parsed"] == 1
    assert diag["out_of_range"] == [2]


def test_range_full_span3_max3_regression():
    # 原有行为，不许变：[1-3] max_index=3 全部有效
    indices, diag = parse_citations("[1-3]。", 3)
    assert indices == [1, 2, 3]
    assert diag["parsed"] == 3
    assert diag["out_of_range"] == []


def test_range_full_span2_max2_regression():
    # 原有行为，不许变：[1-2] max_index=2 全部有效
    indices, diag = parse_citations("[1-2]。", 2)
    assert indices == [1, 2]
    assert diag["parsed"] == 2
    assert diag["out_of_range"] == []


def test_range_absurd_wide_max3_regression():
    # 荒谬跨度 [1-99] max_index=3 仍整段丢 + wide_range（放宽判据不能什么都展开）
    indices, diag = parse_citations("[1-99]。", 3)
    assert indices == []
    assert diag["parsed"] == 0
    assert diag["out_of_range"] == []
    assert diag["parse_fail_count"] == 1
    assert diag["unparsed"][0]["kind"] == "wide_range"


# ---- 需求 3 防回归：build_citations 下标用 base 计算，不写死 -1 ----

def test_build_citations_zero_base_maps_to_first(monkeypatch):
    """把 CITATION_INDEX_BASE 改成 0，传 indices=[0]，0 应映射到 retrieved[0]（snippet=AAA）。
    若实现仍写死 n-1，则 0-1=-1 取到 BBB，本条必红。"""
    monkeypatch.setattr(backend, "CITATION_INDEX_BASE", 0)
    retrieved = [
        {"content": "AAA", "source": "a.txt", "chunk_no": 1, "score": 0.9},
        {"content": "BBB", "source": "b.txt", "chunk_no": 2, "score": 0.8},
    ]
    citations = build_citations("", retrieved, [0])
    assert len(citations) == 1
    assert citations[0]["snippet"] == "AAA"


def test_build_citations_zero_base_maps_index_one(monkeypatch):
    """base=0 时 indices=[1] 应映射到 retrieved[1]（BBB），防 n-CITATION_INDEX_BASE 在 base=1 之外出错的互补。"""
    monkeypatch.setattr(backend, "CITATION_INDEX_BASE", 0)
    retrieved = [
        {"content": "AAA", "source": "a.txt", "chunk_no": 1, "score": 0.9},
        {"content": "BBB", "source": "b.txt", "chunk_no": 2, "score": 0.8},
    ]
    citations = build_citations("", retrieved, [1])
    assert len(citations) == 1
    assert citations[0]["snippet"] == "BBB"


# ---- 需求 4：括号必须配对，[1】 不算引用 ----

def test_mismatched_bracket_not_a_citation():
    """左括号 [ 配右括号 】，错配 → 不算引用。"""
    indices, diag = parse_citations("[1】。", 3)
    assert indices == []
    assert diag["parsed"] == 0


# ---- 需求（本轮）：wide_range 之后用 continue 而非 return，混合块后续 effective 编号仍处理 ----

def test_wide_range_continue_keeps_trailing_valid():
    """[1-99,2] max=3：[1-99] 荒谬跨度进 wide_range，但后面的 2 必须仍被处理。
    若改回 return，2 会被吞 → 本条必红。"""
    indices, diag = parse_citations("[1-99,2]a", 3)
    assert indices == [2]
    assert diag["parsed"] == 1
    assert diag["out_of_range"] == []
    assert any(u["kind"] == "wide_range" for u in diag["unparsed"])


# ---- 需求（本轮）：capsys 验证日志截断只发生在 print，不污染返回值 ----

_ANSWER_12_OOR = (
    "[11][12][13][14][15][16][17][18][19][20][21][22]"
)

_RETRIEVED_3 = [
    {"content": "甲" * 50, "source": "a.txt", "chunk_no": 1, "score": 0.9},
    {"content": "乙" * 50, "source": "b.txt", "chunk_no": 2, "score": 0.8},
    {"content": "丙" * 50, "source": "c.txt", "chunk_no": 3, "score": 0.7},
]


def test_log_truncation_only_in_print_not_in_return(monkeypatch, capsys):
    """
    12 个越界编号：print 只打前 10 个 + 截断标记，但返回体里 out_of_range 必须完整 12 个。
    参照 test_chat_context.py 的 mock 方式，不调真实模型、不起服务。
    """
    backend.sessions.clear()
    monkeypatch.setattr(backend, "call_llm", lambda msgs: _ANSWER_12_OOR)
    monkeypatch.setattr(
        backend.vector_store, "search_relevant_chunks",
        lambda q, k=3, timing=None: list(_RETRIEVED_3))

    resp = backend.chat(backend.ChatRequest(session_id="s1", message="问题"))
    captured = capsys.readouterr().out

    # 断言 1：stdout 出现截断标记（形如 "(共12"）
    assert "(共12" in captured
    # 断言 2：第 11 个编号 21 没被打印出来 → 是真截断，不是全打印再补尾巴
    assert "21" not in captured.split("out_of_range=[")[1]
    # 断言 3：返回体 out_of_range 是完整 12 个 → 截断没污染返回值
    assert resp["citation_diag"]["out_of_range"] == [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
