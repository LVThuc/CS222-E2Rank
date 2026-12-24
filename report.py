"""Print nDCG@10 and average seconds per query for the five pipelines."""
import argparse
import json
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def report(root):
    bm = root / "bm25"
    slides = read(bm/"slides.json") if root.name == "reference" else {}
    print("dataset n BM25 RQ3 BM25+E2R Dense Self | seconds/query RQ3 BM25+E2R Dense Self")
    for name in ("dl19", "scifact", "VieQuADRetrieval", "VixSTORY", "ViHERMES"):
        rank = read(root/"rank"/name/"summary.json")
        n = rank["queries"]
        scores = [rank[key]["NDCG@10"] for key in ("bm25_metrics","rankqwen3_metrics")]
        times = [rank["mean_seconds_per_query"]]
        path = bm/f"{name}.verified.json"
        result = read(path) if path.exists() else slides[name]
        assert result.get("queries", n) == n
        scores.append(result["ndcg_at_10"])
        if name in ("dl19","scifact"):
            if slides:
                seconds = slides[name]["doc_seconds"] + slides[name]["query_seconds"]
            else:
                log = (bm/f"{name}.jsonl.log").read_text()
                seconds = sum(float(re.findall(f"encode {key} time: ([0-9.]+)",log)[-1])
                              for key in ("doc","query"))
        else:
            seconds = slides[name]["seconds_per_query"] if slides else read(bm/f"{name}.jsonl")["seconds"]/n
        times.append(seconds)
        if name != "dl19":
            dense = read(root/"dense"/name/"summary.json")
            assert dense["queries"] == n
            scores.extend(dense[key]["NDCG@10"] for key in ("dense_metrics","reranked_metrics"))
            t = dense["timing"]
            times.extend([(t["retrieval_query_encoding_seconds"]+t["exact_top100_seconds"])/n,
                          (t["rerank_prompt_preparation_seconds"]+t["rerank_loop_seconds"])/n])
        print(name,n,*(f"{v*100:.2f}" for v in scores),"— —" if name=="dl19" else "",
              "|",*(f"{v:.4f}" for v in times),"— —" if name=="dl19" else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference",action="store_true")
    report(Path("reference" if parser.parse_args().reference else "results"))
