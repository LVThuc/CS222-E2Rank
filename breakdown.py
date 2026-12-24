"""Regenerate hop and agent tables from the local per-query outputs."""
import json
import sys
from math import log2, comb
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def hops(dense, rank, data):
    import pyarrow.parquet as pq
    for name in ("VixSTORY", "ViHERMES"):
        levels = {str(x["id"]): int(x["hop_level"]) for x in pq.read_table(
            data / name / "data/test.parquet", columns=["id", "hop_level"]).to_pylist()}
        initial = json.loads((dense/name/"retrieval.json").read_text())["queries"]
        final = {x["query_id"]: x["reranked_ids"] for x in rows(dense/name/"reranked-queries.jsonl")}
        rq = {x["query_id"]: x for x in rows(rank/name/"queries.jsonl")}
        assert levels.keys() == initial.keys() == final.keys() == rq.keys()
        values = []
        for q, level in levels.items():
            gold = set(initial[q]["qrels"])
            docids = initial[q]["candidate_ids"]
            def ndcg(ids):
                weights = [1/log2(i+2) for i in range(10)]
                return sum(w for d,w in zip(ids,weights) if d in gold)/sum(weights[:len(gold)])
            values.append((level, ndcg(rq[q]["bm25_top100"]), ndcg(rq[q]["reranked"]),
                           ndcg(docids), ndcg(final[q]), len(gold.intersection(docids))/len(gold)))
        print(name, "hop n BM25 RankQwen3 Dense Self Dense-R@100")
        for h in range(1,6):
            group = [v[1:] for v in values if v[0] == h]
            print(h,len(group),*(round(mean(v)*100,2) for v in zip(*group)))


def agent(data, results):
    types = {q["id"]: q["type"] for q in json.loads((data/"questions.json").read_text())}
    scores = {}
    print("backend type n EM F1 EvRec AllEv EM|AllEv errors")
    for name in ("e5","e2","self"):
        table = {r["id"]: r for r in rows(results/(name+".jsonl"))}
        assert types.keys() == table.keys()
        scores[name] = {q: r["em"] for q,r in table.items()}
        for label in ["all",*sorted(set(types.values()))]:
            group = [r for q,r in table.items() if label=="all" or types[q]==label]
            full = [r for r in group if r["evidence_recall"]==1]
            print(name,label,len(group),*(round(100*mean(r[k] for r in group),2)
                  for k in ("em","f1","evidence_recall")),round(100*len(full)/len(group),2),
                  round(100*mean(r["em"] for r in full),2) if full else "-",
                  sum(r["status"]!="answer" for r in group))
    for base in ("e5","e2"):
        diff = [scores["self"][q]-scores[base][q] for q in types]
        n = sum(v!=0 for v in diff)
        p = 2*sum(comb(n,i) for i in range(min(diff.count(1),diff.count(-1))+1))/2**n
        print("McNemar self vs",base,round(min(p,1),4))


if __name__ == "__main__":
    if sys.argv[1:] == ["agent"]:
        agent(Path("agent/data"), Path("agent/results"))
    else:
        hops(Path("results/dense"), Path("results/rank"), Path("data"))
