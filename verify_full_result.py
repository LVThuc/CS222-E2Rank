"""Check that a full E2Rank run scored the official/prepared candidates."""
import collections
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
dataset, output = sys.argv[1:]
rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
assert len(rows) == 1, f"{dataset}: expected one full result record"
row = rows[0]

if dataset in ("dl19", "scifact"):
    source = {"dl19": "dl19_top100.jsonl", "scifact": "SciFact/scifact_top100.jsonl"}[dataset]
    with (root / "data" / source).open() as handle:
        queries = [json.loads(line) for line in handle]
    expected = {
        str(hits[0]["qid"]): {h["docid"].replace(" ", "_") for h in hits}
        for hits in (query["hits"] for query in queries)
    }
    run = root / "E2Rank" / row["results"]["output_dir"] / f"eval_{dataset}_top100_pass0.txt"
    rankings = collections.defaultdict(list)
    with run.open() as handle:
        for line in handle:
            qid, _, doc, rank, _, _ = line.split()
            assert int(rank) == len(rankings[qid]) + 1
            rankings[qid].append(doc)
    metrics = row["results"][dataset]["pass0"]["metrics"]
else:
    plan = json.loads((root / "prepared" / f"{dataset}.json").read_text())
    expected = {qid: set(docs) for qid, docs in plan["candidates"].items()}
    rankings = row["rankings"]
    assert row["queries"] == len(expected)
    assert row["candidate_documents"] == sum(map(len, rankings.values()))
    metrics = row["reranked"]

assert expected.keys() == rankings.keys()
assert all(len(rankings[qid]) == len(docs) and set(rankings[qid]) == docs
           for qid, docs in expected.items())
assert math.isfinite(metrics["NDCG@10"]) and 0 <= metrics["NDCG@10"] <= 1
print(json.dumps({"dataset": dataset, "queries": len(expected),
                  "documents_ranked": sum(map(len, rankings.values())),
                  "ndcg_at_10": metrics["NDCG@10"]}))
