#reranker 模型本地就绪校验。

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
    # 用与加载器同一函数解析目录：下载到哪 == 加载找哪，避免 A/B 两处漂移。
    model_dir = rerank.resolve_model_dir()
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
