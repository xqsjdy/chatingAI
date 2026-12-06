# scripts/smoke_rerank.py
import os, time
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

t0 = time.time()
from sentence_transformers import CrossEncoder
m = CrossEncoder(r"E:\chatingAI\models\bge-reranker-base", device="cpu")
print(f"load          {time.time()-t0:.1f}s", flush=True)

q = "没办食品经营许可证就开店卖吃的，会被怎么处理"
d = "违反本法规定，未取得食品生产经营许可从事食品生产经营活动的，由县级以上人民政府食品安全监督管理部门没收违法所得"
pairs = [(q, d)] * 30

t = time.time(); m.predict(pairs, batch_size=32); dt32 = time.time() - t
print(f"30 pairs bs=32  {dt32:.2f}s  -> {dt32/30*1000:.0f} ms/pair", flush=True)

t = time.time(); m.predict(pairs, batch_size=8); dt8 = time.time() - t
print(f"30 pairs bs=8   {dt8:.2f}s  -> {dt8/30*1000:.0f} ms/pair", flush=True)

t = time.time(); m.predict(pairs[:1])
print(f"1 pair          {time.time()-t:.2f}s", flush=True)
print(f"ETA 25q*30c     {dt32*25:.0f}s", flush=True)
