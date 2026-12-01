"""真实链路冒烟探针：不 mock，跑真实 Chroma + 真实 bge 模型。

依次执行 9 步，每步打印 OK/FAIL + 关键实测值；任一步失败打印完整 Traceback 后
继续下一步，最后汇总失败清单，有失败则 exit 1。只在本地/提交前跑，不进 CI
门禁（要下模型、要网络）。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("ZHIPU_API_KEY", "test-key")

import shutil
import sys
import tempfile
import traceback

# scripts/ 的父目录 = 项目根，挂进 sys.path（否则 python scripts/probe_real.py 时
# sys.path[0] 是 scripts/，import vector_store 会找不到）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vector_store

UNIQUE_WORD = "水星计划"
failed = []

# s3 的 added 供 s6 对比（模块级共享，闭包跨 step 传递状态）
_ADDED_FIRST = {"n": None}


def step(name, fn):
    print(f"\n=== STEP {name} ===")
    try:
        result = fn()
        print(f"OK: {result!r}")
    except Exception:
        failed.append(name)
        print("FAIL:")
        traceback.print_exc()


def main():
    kb = tempfile.mkdtemp(prefix="probe_kb_")
    docdir = tempfile.mkdtemp(prefix="probe_docs_")

    # 1. 初始化真实向量库（加载 bge 模型）
    def s1():
        vs = vector_store.init_vector_store(kb)
        return f"store={type(vs).__name__}"

    step("1.init_vector_store", s1)

    # 2. embed_query("测试")：维度 512，L2 范数≈1（encode_kwargs 归一化生效）
    def s2():
        store = vector_store.get_store()
        vec = store._embedding_function.embed_query("测试")
        l2 = sum(x * x for x in vec) ** 0.5
        assert len(vec) == 512, f"期望 512 维，实际 {len(vec)}"
        assert 0.99 < l2 < 1.01, f"L2 范数应≈1，实际 {l2}"
        return {"dim": len(vec), "l2": l2}

    step("2.embed_query(测试) 长度/L2", s2)

    # 3. add_document 首传含唯一关键词的 txt，记录 added 数
    def s3():
        path = os.path.join(docdir, "probe_doc.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                f"本段是唯一关键词 {UNIQUE_WORD} 所在的真实文档正文，"
                f"内容足够长以便切出块来验证。关键词 {UNIQUE_WORD} 只出现在这份文档里。"
            )
        added, removed = vector_store.add_document(path, "txt", source="probe.txt")
        assert added >= 1, f"首传 added 应>=1，实际 {added}"
        _ADDED_FIRST["n"] = added
        return (added, removed)

    step("3.add_document 首传", s3)

    # 4. search 唯一关键词：至少 1 条，score 落在 [-1, 1]
    def s4():
        res = vector_store.search_relevant_chunks(UNIQUE_WORD)
        assert len(res) >= 1, f"应命中至少 1 条，实际 {len(res)}"
        for content, src, score in res:
            assert -1 <= score <= 1, f"score 出界: {score}"
        return [(src, round(score, 4)) for _, src, score in res]

    step("4.search_relevant_chunks(唯一关键词)", s4)

    # 5. 同名重传：差集删除应移除旧块，removed_old>=1
    def s5():
        path = os.path.join(docdir, "probe_doc_v2.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                f"这是 {UNIQUE_WORD} 的第二个版本正文，内容与首传完全不同，"
                f"以便触发差集删除把旧块移除。关键词 {UNIQUE_WORD} 仍在。"
            )
        added, removed = vector_store.add_document(path, "txt", source="probe.txt")
        assert removed >= 1, f"同名重传 removed_old 应>=1，实际 {removed}"
        return (added, removed)

    step("5.同名重传(差集删除)", s5)

    # 6. 库内该 source 总块数 == s3 的 added（没有翻倍）
    def s6():
        store = vector_store.get_store()
        got = store.get(where={"source": "probe.txt"}, include=[])
        n = len(got.get("ids", []) or [])
        assert n == _ADDED_FIRST["n"], f"块数应={_ADDED_FIRST['n']}，实际 {n}（翻倍）"
        return {"expected": _ADDED_FIRST["n"], "actual": n}

    step("6.库内总块数(未翻倍)", s6)

    # 7. store_chunks([], "probe.txt")：空块短路返回 (0,0) 且不删旧块
    def s7():
        store = vector_store.get_store()
        before = len(store.get(where={"source": "probe.txt"}, include=[])["ids"])
        added, removed = vector_store.store_chunks([], "probe.txt")
        assert (added, removed) == (0, 0), f"空块应 (0,0)，实际 ({added},{removed})"
        after = len(store.get(where={"source": "probe.txt"}, include=[])["ids"])
        assert after == before, f"空块不应增删块：{before} -> {after}"
        return {"before": before, "after": after, "return": (added, removed)}

    step("7.store_chunks(空块) 不删旧数据", s7)

    # 8. 0 字节 PDF：断言抛异常，打印实际异常类型 / MRO / 消息（不预设 ValueError）
    def s8():
        bad = os.path.join(docdir, "empty.pdf")
        with open(bad, "wb") as f:
            pass  # 0 字节
        try:
            vector_store.parse_document(bad, "pdf")
        except Exception as e:
            mro = " < ".join(c.__name__ for c in type(e).__mro__)
            return {"type": type(e).__name__, "mro": mro, "msg": str(e)[:80]}
        raise AssertionError("0 字节 PDF 应抛异常，但未抛")

    step("8.parse_document(0字节pdf) 异常类型/MRO", s8)

    # 9. 清理临时目录
    def s9():
        shutil.rmtree(kb, ignore_errors=True)
        shutil.rmtree(docdir, ignore_errors=True)
        return "temp dirs removed"

    step("9.清理临时目录", s9)

    print("\n========== FAILED STEPS ==========")
    if failed:
        print(failed)
        raise SystemExit(1)
    print("无")


if __name__ == "__main__":
    main()
