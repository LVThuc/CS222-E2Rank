import json
import os
import socket
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

run = Path(__file__).resolve().parent / "results/rank"
run.mkdir(parents=True, exist_ok=True)
from evaluate_rankqwen3 import MODEL, MODEL_ID, REVISION, check_inputs, configure_workspace, get_metrics, inputs

configure_workspace()
os.environ["VLLM_USE_V1"] = "1"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
from llm4ranking.model.rankgpt import RankGPT
from llm4ranking.ranker import ListwiseSilidingWindowReranker

order = ("dl19", "ViHERMES", "VixSTORY", "VieQuADRetrieval", "scifact")
config = {
    "model": MODEL_ID, "revision": REVISION, "engine": "vLLM V1",
    "host": socket.gethostname(), "datasets": order, "retriever": "saved BM25",
    "topk": 100, "window": 20, "stride": 10, "truncate_words": 300,
    "max_model_len": 40960, "max_new_tokens": 128, "temperature": 0.0,
    "thinking": False, "batch_size_queries": 1, "gpu_memory_utilization": 0.81,
    "enforce_eager": False, "prefix_cache_reset_before_each_query": True,
}
config_file = run / "config-40960.json"
if config_file.exists():
    if json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        raise RuntimeError("Existing run configuration differs")
else:
    config_file.write_text(json.dumps(config, indent=2) + "\n")

started = perf_counter()
rankgpt = RankGPT(model_type="vllm", model_args={
    "model": str(MODEL), "dtype": "bfloat16", "max_model_len": 40960,
    "max_num_seqs": 32, "gpu_memory_utilization": 0.81, "enforce_eager": False,
    "swap_space": 0, "generation_config": "vllm",
})
startup = perf_counter() - started
ranker = ListwiseSilidingWindowReranker()

def evaluate_query(qid, queries, corpus, qrels, candidates):
    if rankgpt.lm.model.reset_prefix_cache() is False:
        raise RuntimeError("Could not reset vLLM prefix cache")
    original = candidates[qid]
    started = perf_counter()
    _, indices, trace = ranker.rerank(
        query=queries[qid], candidates=[corpus[docid] for docid in original],
        ranking_func=rankgpt, window_size=20, step=10, truncate_length=300,
        max_new_tokens=128, temperature=0.0, return_indices=True, return_record=True,
    )
    seconds = perf_counter() - started
    if sorted(indices) != list(range(len(original))) or not trace.lm_outputs:
        raise RuntimeError(f"Invalid RankQwen3 trace for {qid}")
    return {
        "query_id": qid, "query": queries[qid], "qrels": qrels[qid], "bm25_top100": original,
        "reranked": [original[i] for i in indices], "seconds": seconds,
        "window_generations": [window.text for window in trace.lm_outputs],
    }

for dataset in order:
    folder = run / dataset
    folder.mkdir(exist_ok=True)
    summary_file = folder / "summary.json"
    if summary_file.exists():
        continue
    trace_file = folder / "queries.jsonl"
    queries, corpus, qrels, candidates = inputs(dataset)
    check_inputs(dataset, queries, corpus, qrels, candidates)
    ids = list(queries)
    if dataset == "VixSTORY":
        for qid in ids[1:3]:
            evaluate_query(qid, queries, corpus, qrels, candidates)
    rows = []
    with trace_file.open("a+b") as trace:
        trace.seek(0)
        while data := trace.readline():
            if not data.endswith(b"\n"):
                trace.truncate(trace.tell() - len(data))
                break
            row = json.loads(data)
            qid = ids[len(rows)]
            if (row["query_id"] != qid or row["qrels"] != qrels[qid]
                    or row["bm25_top100"] != candidates[qid]
                    or sorted(row["reranked"]) != sorted(candidates[qid])):
                raise RuntimeError(f"Saved rows differ from inputs for {dataset}/{qid}")
            rows.append(row)
        print(f"START {dataset} {len(rows)}/{len(ids)}", flush=True)
        for qid in ids[len(rows):]:
            row = evaluate_query(qid, queries, corpus, qrels, candidates)
            row["max_model_len"] = 40960
            trace.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
            trace.flush()
            os.fsync(trace.fileno())
            rows.append(row)
            if len(rows) <= 3 or len(rows) % 10 == 0 or len(rows) == len(ids):
                print(f"{dataset} {len(rows)}/{len(ids)} {mean(x['seconds'] for x in rows[-20:]):.3f} s/query", flush=True)
    durations = [row["seconds"] for row in rows]
    summary = {
        "dataset": dataset, "queries": len(rows), "engine_startup_seconds": startup,
        "rerank_seconds": sum(durations), "mean_seconds_per_query": mean(durations),
        "median_seconds_per_query": median(durations),
        "bm25_metrics": get_metrics(qrels, candidates),
        "rankqwen3_metrics": get_metrics(qrels, {row["query_id"]: row["reranked"] for row in rows}),
    }
    temp = summary_file.with_suffix(".part")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(summary_file)
    print(f"DONE {dataset} {json.dumps(summary)}", flush=True)
