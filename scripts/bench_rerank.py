# 重排层性能基线：离线、不碰 chroma 写入、不调 LLM。
#
# 目的：量化「逐条 predict（bs=1）」与「一次传 30 对（batch, bs=32）」两种调法的
# ms/pair，只对比推理耗时。模型加载单独计时，不放进推理数字。
# 不改 rerank.py 逻辑——只观测它当前是不是已经在批量传。
# 数据源：eval/corpus_food_law/食品安全法.txt 用真实 split_document 切块，
#         取前 30 条（约 300 字/块，接近线上 350 档），只读，不碰 chroma 写入。
# 用法：D:\anaconda3\python.exe scripts\bench_rerank.py

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import vector_store
import rerank
from sentence_transformers import CrossEncoder

CORPUS = os.path.join(ROOT, "eval", "corpus_food_law", "食品安全法.txt")
N = 30
WARM = 3
QUERY = "违反食品安全法的法律责任由哪一条规定？"


def _load_chunks(n=N):
    """真实语料切块，取前 n 条做候选。只读，不写库。"""
    text = open(CORPUS, encoding="utf-8").read()
    chunks = [c for c in vector_store.split_document(text)][:n]
    if len(chunks) < n:
        raise SystemExit(f"语料切块不足 {n} 条，实得 {len(chunks)}")
    mean_len = sum(len(c) for c in chunks) / len(chunks)
    return chunks, mean_len


def _time_ms(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1000 / reps


def main():
    chunks, mean_len = _load_chunks()
    pairs = [(QUERY, c) for c in chunks]

    # 1) 模型加载单独计时：不进推理耗时。
    t0 = time.perf_counter()
    enc = CrossEncoder(rerank.resolve_model_dir(), device="cpu")
    load_ms = (time.perf_counter() - t0) * 1000

    # 2) 逐条 predict bs=1。
    for _ in range(WARM):
        for p in pairs:
            enc.predict([p], batch_size=1)
    item_ms = _time_ms(lambda: [enc.predict([p], batch_size=1) for p in pairs], WARM) / len(pairs)

    # 3) 一次传 30 对，bs=32。
    for _ in range(WARM):
        enc.predict(pairs, batch_size=32)
    batch_ms = _time_ms(lambda: enc.predict(pairs, batch_size=32), WARM) / len(pairs)

    print(f"blocks: {len(chunks)}, mean_len: {mean_len:.0f}")
    print(f"load_ms(模型加载, 不计推理): {load_ms:.1f}")
    print(f"predict bs=1 逐条: {item_ms:.2f} ms/pair")
    print(f"predict bs=32 一次30对: {batch_ms:.2f} ms/pair")
    print(f"批量/逐条 比值: {batch_ms / item_ms:.2f}")


if __name__ == "__main__":
    main()
