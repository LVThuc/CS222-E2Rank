"""Evaluate dense retrieval and E2Rank self-reranking on the same candidates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from evaluate_vi import ROOT, configure_workspace, load_inputs, trec_scores

DATASETS = ("scifact", "VieQuADRetrieval", "VixSTORY", "ViHERMES")
TOP_K = 100
PROMPT_K = 20
WORD_CAP = 1024
CONTEXT_LIMIT = 40960
BATCH_TOKENS = 18000
BATCH_SEQS = 48


def inputs(name):
    if name != "scifact":
        return load_inputs(name)
    from pyarrow.parquet import read_table

    root = ROOT / "data" / "SciFact"
    qrels = {}
    for line in (root / "qrels.beir-v1.0.0-scifact.test.txt").read_text().splitlines():
        qid, _, docid, relevance = line.split()
        qrels.setdefault(qid, {})[docid] = int(relevance)
    corpus = {
        str(row["_id"]): "\n".join(filter(None, (row.get("title"), row["text"])))
        for row in read_table(root / "dense-corpus.parquet").to_pylist()
    }
    queries = {}
    with (root / "scifact_top100.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            queries[str(row["hits"][0]["qid"])] = row["query"]
    if len(corpus) != 5183 or len(queries) != 300:
        raise ValueError("SciFact corpus or query split differs from BEIR")
    return queries, corpus, qrels


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False)
        handle.write("\n")
    temp.replace(path)


def metrics(qrels, rankings):
    from llm4ranking.evaluation.trec_eval import compute_metrics

    result = compute_metrics(qrels, trec_scores(rankings), k_values=(10, 100))
    for k in (10, 100):
        full = sum(
            bool(gold := {doc for doc, rel in qrels[qid].items() if rel > 0})
            and gold.issubset(order[:k])
            for qid, order in rankings.items()
        )
        result[f"AllEvidence@{k}"] = round(full / len(rankings), 4)
    return result


def token_lengths(tokenizer, texts):
    lengths = []
    for start in range(0, len(texts), 32):
        lengths.extend(tokenizer(texts[start:start + 32], return_length=True, verbose=False)["length"])
    if not lengths or max(lengths) > CONTEXT_LIMIT:
        raise ValueError(f"Unsupported prompt length: {max(lengths, default=0)}")
    return lengths


def batch_indices(lengths, *, group_by_length=False):
    order = range(len(lengths))
    if group_by_length:
        order = sorted(order, key=lengths.__getitem__)
    batch, count = [], 0
    for index in order:
        length = lengths[index]
        if batch and (len(batch) == BATCH_SEQS or count + length > BATCH_TOKENS):
            yield batch
            batch, count = [], 0
        batch.append(index)
        count += length
    if batch:
        yield batch


def encode_batch(engine, texts):
    import torch

    outputs = engine.embed(texts, use_tqdm=False)
    vectors = torch.tensor([item.outputs.embedding for item in outputs], dtype=torch.float32)
    if vectors.ndim != 2 or len(vectors) != len(texts) or not torch.isfinite(vectors).all():
        raise RuntimeError("Unexpected or nonfinite embedding output")
    return vectors


def encode_all(engine, texts, label):
    import torch
    from tqdm import tqdm

    lengths = token_lengths(engine.get_tokenizer(), texts)
    vectors = None
    with tqdm(total=len(texts), desc=label, unit="text", mininterval=3) as progress:
        for batch in batch_indices(lengths, group_by_length=True):
            chunk = encode_batch(engine, [texts[i] for i in batch])
            if vectors is None:
                vectors = torch.empty((len(texts), chunk.shape[1]), dtype=chunk.dtype)
            vectors[batch] = chunk
            progress.update(len(batch))
    return vectors


def create_prompt(tokenizer, template, query, docs):
    content = template.format(
        query=query,
        documents="\n".join(f"[{i}] {doc}" for i, doc in enumerate(docs, 1)),
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def select_prompt(indices, relevance, vectors, method):
    if method != "mmr":
        return indices[:PROMPT_K].tolist()
    docs = vectors[indices]
    similarity = docs @ docs.T
    selected = [0]
    for _ in range(1, PROMPT_K):
        score = 0.7 * relevance[indices] - 0.3 * similarity[:, selected].amax(dim=1)
        score[selected] = -float("inf")
        selected.append(int(score.argmax()))
    return indices[selected].tolist()


def run(name, output, limit, pilot=None):
    import torch
    from eval import EVAL_PROMPTS, EvalModel
    from tqdm import tqdm
    from vllm import LLM
    from vllm.config import PoolerConfig

    queries, corpus, qrels = inputs(name)
    if pilot:
        import random
        from pyarrow.parquet import read_table
        rows = read_table(ROOT / "data/VixSTORY/data/validation.parquet").to_pylist()
        rng = random.Random(42)
        sample = [row for h in range(2, 6) for row in
                  rng.sample([r for r in rows if int(r["hop_level"]) == h], 8)]
        queries = {str(r["id"]): r["question"] for r in sample}
        qrels = {str(r["id"]): dict.fromkeys(map(str, r["context_ids"]), 1) for r in sample}
    if not queries or queries.keys() != qrels.keys():
        raise ValueError("Query IDs and qrels differ")
    if any(not rel or not rel.keys() <= corpus.keys() for rel in qrels.values()):
        raise ValueError("Missing collection documents referenced by qrels")
    if limit is not None:
        queries = dict(list(queries.items())[:limit])
        qrels = {qid: qrels[qid] for qid in queries}
    output.mkdir(parents=True, exist_ok=False)
    qids = list(queries)
    docids = sorted(corpus)
    texts = {doc: " ".join(corpus[doc].split()[:WORD_CAP]) for doc in docids}
    report = {
        "dataset": name, "queries": len(queries), "corpus_documents": len(corpus),
        "checkpoint": "Alibaba-NLP/E2Rank-0.6B@7c82f7c8a74f14edcb5668ebe928d6865874afd5",
        "max_document_words": WORD_CAP, "rank_candidates": TOP_K, "prompt_documents": PROMPT_K,
        "retriever": "E2Rank exact cosine, full corpus", "reranker": "same E2Rank, listwise prompt",
        "max_batched_tokens_per_request": BATCH_TOKENS,
        "timing": {},
    }
    timing = report["timing"]
    print(json.dumps({key: value for key, value in report.items() if key != "timing"}), flush=True)
    start = perf_counter()
    engine = LLM(
        str(ROOT / "model"), task="embed", dtype="bfloat16",
        override_pooler_config=PoolerConfig(pooling_type="LAST", normalize=True),
        max_model_len=CONTEXT_LIMIT, max_num_batched_tokens=CONTEXT_LIMIT,
        max_num_seqs=BATCH_SEQS, enable_prefix_caching=True, enforce_eager=True, swap_space=0,
    )
    timing["model_startup_seconds"] = round(perf_counter() - start, 3)
    start = perf_counter()
    doc_vectors = encode_all(engine, [texts[d] + "<|endoftext|>" for d in docids], "Corpus embeddings")
    timing["corpus_encoding_seconds"] = round(perf_counter() - start, 3)
    start = perf_counter()
    query_template = EVAL_PROMPTS["scifact" if name == "scifact" else "nfc"][1]
    query_vectors = encode_all(
        engine, [query_template.format(query=queries[qid]) + "<|endoftext|>" for qid in qids],
        "Retrieval query embeddings",
    )
    timing["retrieval_query_encoding_seconds"] = round(perf_counter() - start, 3)
    start = perf_counter()
    candidate_scores = query_vectors @ doc_vectors.T
    candidate_indices = candidate_scores.argsort(dim=1, descending=True, stable=True)[:, :TOP_K]
    rankings = {qid: [docids[j] for j in indices.tolist()] for qid, indices in zip(qids, candidate_indices)}
    if not all(len(order) == len(set(order)) == TOP_K for order in rankings.values()):
        raise ValueError("Incomplete dense candidate lists")
    timing["exact_top100_seconds"] = round(perf_counter() - start, 3)
    report["dense_metrics"] = metrics(qrels, rankings)
    atomic_json(output / "retrieval.json", {
        "metrics": report["dense_metrics"], "timing": timing,
        "queries": {qid: {
            "query": queries[qid], "qrels": qrels[qid], "candidate_ids": rankings[qid],
            "scores": candidate_scores[i, indices].tolist(),
        } for i, (qid, indices) in enumerate(zip(qids, candidate_indices))},
    })
    print("Dense retrieval:", json.dumps(report["dense_metrics"]), flush=True)

    start = perf_counter()
    tokenizer = engine.get_tokenizer()
    template = EvalModel.listwise_prompt_template
    prompt_ids = {
        q: [docids[j] for j in select_prompt(candidate_indices[i], candidate_scores[i], doc_vectors, pilot)]
        for i, q in enumerate(qids)
    }
    if pilot:
        counts = [len(set(prompt_ids[q]) & set(qrels[q])) / len(qrels[q]) for q in qids]
        report.update(pilot=pilot, seed=42, prompt_recall=sum(counts)/len(counts),
                      full_prompt=counts.count(1.0))
    prompts = [create_prompt(tokenizer, template, queries[qid],
                             [texts[d] for d in prompt_ids[qid]]) for qid in qids]
    lengths = token_lengths(tokenizer, prompts)
    timing["rerank_prompt_preparation_seconds"] = round(perf_counter() - start, 3)
    report["longest_rerank_prompt_tokens"] = max(lengths)
    rerank_seconds = 0.0
    reranked = {}
    start = perf_counter()
    with (output / "reranked-queries.jsonl").open("w", encoding="utf-8") as log:
        with tqdm(total=len(prompts), desc="Rerank query embeddings", unit="query", mininterval=5) as progress:
            for batch in batch_indices(lengths):
                before = perf_counter()
                vectors = encode_batch(engine, [prompts[i] for i in batch])
                elapsed = perf_counter() - before
                rerank_seconds += elapsed
                for vector, i in zip(vectors, batch, strict=True):
                    qid = qids[i]
                    scores = (vector.unsqueeze(0) @ doc_vectors[candidate_indices[i]].T).flatten()
                    order = scores.argsort(descending=True).tolist()
                    reranked[qid] = [rankings[qid][j] for j in order]
                    if len(order) != TOP_K or set(reranked[qid]) != set(rankings[qid]):
                        raise RuntimeError(f"Reranker changed candidates for {qid}")
                    log.write(json.dumps({
                        "query_id": qid, "prompt_ids": prompt_ids[qid],
                        "prompt_tokens": lengths[i], "reranked_ids": reranked[qid],
                        "scores": scores[order].tolist(), "batch_size": len(batch),
                        "batch_embedding_seconds": round(elapsed, 4),
                    }) + "\n")
                log.flush()
                progress.update(len(batch))
    timing["rerank_query_encoding_seconds"] = round(rerank_seconds, 3)
    timing["rerank_loop_seconds"] = round(perf_counter() - start, 3)
    if reranked.keys() != rankings.keys():
        raise RuntimeError("Rerank did not score all evaluated queries")
    report["reranked_metrics"] = metrics(qrels, reranked)
    atomic_json(output / "summary.json", report)
    print("Final:", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pilot", choices=["top20", "mmr"])
    args = parser.parse_args()
    if args.pilot and (args.dataset != "VixSTORY" or args.limit):
        parser.error("Pilot requires VixSTORY without --limit")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        parser.error("--output must be under the workspace results directory")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    configure_workspace()
    run(args.dataset, output, args.limit, args.pilot)


if __name__ == "__main__":
    main()
