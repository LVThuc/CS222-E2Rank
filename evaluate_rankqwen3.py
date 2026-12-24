"""Run the author's RankQwen3 checkpoint on the project's fixed BM25 candidates."""

from collections import defaultdict
import json
from pathlib import Path

from evaluate_vi import ROOT, configure_workspace, load_inputs, trec_scores

MODEL_ID = "liuqi6777/RankQwen3-0.6B"
REVISION = "b7e2d89510e83a0b5b7b4e8163dd8b2210ae4f64"
MODEL = ROOT / "models" / "RankQwen3-0.6B"
DATASETS = ("dl19", "scifact", "VieQuADRetrieval", "VixSTORY", "ViHERMES")
WINDOW = 20
STRIDE = 10
BASELINES = dict(zip(DATASETS, (0.5058, 0.6789, 0.4961, 0.2524, 0.5568)))


def inputs(name):
    if name not in ("dl19", "scifact"):
        queries, corpus, qrels = load_inputs(name)
        plan = json.loads((ROOT / "prepared" / f"{name}.json").read_text())
        candidates = plan["candidates"]
        return queries, corpus, qrels, candidates

    filename, qrels_file = {
        "dl19": ("dl19_top100.jsonl", "qrels.dl19-passage.txt"),
        "scifact": ("SciFact/scifact_top100.jsonl", "SciFact/qrels.beir-v1.0.0-scifact.test.txt"),
    }[name]
    qrels = defaultdict(dict)
    with (ROOT / "data" / qrels_file).open() as handle:
        for line in handle:
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = int(rel)
    queries, candidates, corpus = {}, {}, {}
    with (ROOT / "data" / filename).open() as handle:
        for line in handle:
            row = json.loads(line)
            hits = row["hits"]
            qid = str(hits[0]["qid"])
            queries[qid] = row["query"]
            candidates[qid] = []
            for hit in hits:
                docid = str(hit["docid"])
                prior = corpus.setdefault(docid, hit["content"])
                if prior != hit["content"]:
                    raise ValueError(f"Document {docid} has inconsistent text")
                candidates[qid].append(docid)
    return queries, corpus, qrels, candidates


def all_evidence(qrels, ranking, k):
    covered = 0
    for qid, order in ranking.items():
        gold = {docid for docid, label in qrels[qid].items() if label > 0}
        covered += bool(gold) and gold.issubset(order[:k])
    return round(covered / len(ranking), 4)


def get_metrics(qrels, rankings):
    from llm4ranking.evaluation.trec_eval import compute_metrics

    result = compute_metrics(qrels, trec_scores(rankings), k_values=(10, 100))
    result["AllEvidence@10"] = all_evidence(qrels, rankings, 10)
    return result


def check_inputs(name, queries, corpus, qrels, candidates):
    if queries.keys() != candidates.keys() or not queries.keys() <= qrels.keys():
        raise ValueError("Query, candidate and relevance IDs differ")
    if any(
        not 0 < len(ids) <= 100 or len(set(ids)) != len(ids)
        or not set(ids) <= corpus.keys() for ids in candidates.values()
    ):
        raise ValueError("Malformed BM25 candidate lists")
    if get_metrics(qrels, candidates)["NDCG@10"] != BASELINES[name]:
        raise ValueError(f"{name}: BM25 baseline differs from the verified experiment")
