from pathlib import Path
from shutil import copyfile
from huggingface_hub import hf_hub_download, snapshot_download
from evaluate_rankqwen3 import MODEL_ID, REVISION

for repo, revision, dest in [
    ("Alibaba-NLP/E2Rank-0.6B", "7c82f7c8a74f14edcb5668ebe928d6865874afd5", "model"),
    (MODEL_ID, REVISION, "models/RankQwen3-0.6B"),
]:
    snapshot_download(repo, revision=revision, local_dir=dest,
                      allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"])
for name in ("ViHERMES", "VixSTORY", "VieQuADRetrieval"):
    vie = name == "VieQuADRetrieval"
    snapshot_download(("mteb/" if vie else "ura-hcmut/") + name, repo_type="dataset",
                      revision={"VieQuADRetrieval":"1700b6dc1c2d9415fcb6f0350b9493db825e2337",
                                "ViHERMES":"c43556c1173e089d00d3a7fb689bdc220261bfed",
                                "VixSTORY":"acf7b9ef8c1c31363ab76d3992b72b263c61be94"}[name],
                      local_dir="data/" + name,
                      allow_patterns=["*/validation-*.parquet"] if vie else
                      ["data/test.parquet", "data/validation.parquet", "corpus/corpus.parquet"])
root = Path("data/SciFact")
root.mkdir(parents=True, exist_ok=True)
for file in ["bm25/dl19_top100.jsonl", "bm25/scifact_top100.jsonl",
             "topics_and_qrels/qrels.dl19-passage.txt",
             "topics_and_qrels/qrels.beir-v1.0.0-scifact.test.txt"]:
    src = hf_hub_download("liuqi6777/retrieval_results", file, repo_type="dataset",
                         revision="b0564e6f9e31372bd176400091729615fecac5da")
    copyfile(src, (root if "scifact" in file else root.parent) / Path(file).name)
copyfile(hf_hub_download("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet",
                         repo_type="dataset", revision="b3b5335604bf5ee3c4447671af975ea25143d4f5"), root / "dense-corpus.parquet")
