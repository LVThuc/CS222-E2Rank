from huggingface_hub import snapshot_download

for name, repo in [
    ("agent", "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo"),
    ("e5", "intfloat/e5-base-v2"),
    ("e2", "Alibaba-NLP/E2Rank-0.6B"),
]:
    snapshot_download(
        repo,
        revision={"e5": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", "agent": "bd4f5b0e8c19ed95fd0795295a02ed4a6a256daa", "e2": "7c82f7c8a74f14edcb5668ebe928d6865874afd5"}.get(name),
        local_dir="models/" + name,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"],
        max_workers=3,
    )

from huggingface_hub import hf_hub_download
import hashlib

path = hf_hub_download("xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset",
                      revision="612bc5039a457880d9e7d84c3b0a4cf154b70e4f", local_dir="data")
with open(path, "rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"
