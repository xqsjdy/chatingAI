"""reranker 模型本地就绪校验（不再是下载脚本）。

模型已手动落到本地目录 RERANK_MODEL（本仓库不上 CI 下载，见 rerank.py）。
本脚本只做存在性与关键文件校验：config.json / tokenizer / 权重文件在不在，
缺哪个列哪个，返回非零退出码。不进 pytest。

用法：python scripts/dl_reranker.py
"""
import os
import sys

# 复用 rerank.py 里的路径定义，避免两处漂移
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rerank  # noqa: E402

REQUIRED = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "model.safetensors",
]


def main():
    model_dir = rerank.RERANK_MODEL
    print(f"校验本地模型目录：{model_dir}")
    if not os.path.isdir(model_dir):
        print(f"FAIL: 目录不存在 {model_dir}")
        sys.exit(1)
    missing = []
    for f in REQUIRED:
        p = os.path.join(model_dir, f)
        if not os.path.isfile(p):
            missing.append(f)
        else:
            print(f"  ok  {f} ({os.path.getsize(p)} bytes)")
    if missing:
        print("FAIL 缺失：" + ", ".join(missing))
        sys.exit(2)
    print("OK: reranker 本地文件齐备，可离线加载")


if __name__ == "__main__":
    main()
