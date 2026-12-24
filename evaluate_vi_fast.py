"""Batch Vietnamese E2Rank inference and reuse document embeddings per dataset."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from evaluate_vi import (
    DATASETS, PROMPT_DOCUMENTS, ROOT, configure_workspace, load_inputs,
    preparation_key, trec_scores,
)


class PreparedEmbeddings:
    def __init__(self, engine, documents, queries):
        self.engine = engine
        self.documents = documents
        self.queries = queries

    def get_tokenizer(self):
        return self.engine.get_tokenizer()

    def embed(self, inputs, use_tqdm=False):
        if isinstance(inputs, str):
            return [self.queries[inputs]]
        return [self.documents[text] for text in inputs]


def encode_unique(engine, inputs, phase, chunk_size=256):
    from tqdm import tqdm

    embeddings = {}
    with tqdm(total=len(inputs), desc=phase, unit="text") as progress:
        for start in range(0, len(inputs), chunk_size):
            chunk = inputs[start:start + chunk_size]
            outputs = engine.embed(chunk, use_tqdm=False)
            embeddings.update(zip(chunk, outputs, strict=True))
            progress.update(len(chunk))
    return embeddings


def read_work(name, limit):
    plan = json.loads((ROOT / "prepared" / f"{name}.json").read_text())
    if plan["key"] != preparation_key(name):
        raise ValueError(f"CPU preparation for {name} is stale")
    queries, corpus, qrels = load_inputs(name)
    if limit is not None:
        queries = dict(list(queries.items())[:limit])
    candidates = {qid: plan["candidates"][qid] for qid in queries}
    qrels = {qid: qrels[qid] for qid in queries}
    return plan["report"], queries, corpus, qrels, candidates


def make_cache(engine, template, queries, corpus, candidates):
    tokenizer = engine.get_tokenizer()
    used_docs = dict.fromkeys(doc_id for ids in candidates.values() for doc_id in ids)
    docs = {doc_id: " ".join(corpus[doc_id].split()[:1024]) for doc_id in used_docs}
    document_inputs = list(dict.fromkeys(text + "<|endoftext|>" for text in docs.values()))
    query_inputs = []
    for qid, query in queries.items():
        content = template.format(
            query=query,
            documents="\n".join(
                f"[{i}] {docs[doc_id]}"
                for i, doc_id in enumerate(candidates[qid][:PROMPT_DOCUMENTS], 1)
            ),
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        query_inputs.append(prompt)
    document_cache = encode_unique(engine, document_inputs, "Document embeddings")
    query_cache = encode_unique(engine, list(dict.fromkeys(query_inputs)), "Query embeddings")
    return PreparedEmbeddings(engine, document_cache, query_cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=DATASETS, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-seqs", type=int, default=64)
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--uncached", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_seqs < 1 or args.batch_tokens < 1:
        parser.error("batch limits must be positive")

    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        parser.error("--output must be inside the project results directory")
    output.parent.mkdir(exist_ok=True)
    configure_workspace()
    from eval import EvalModel
    from llm4ranking.evaluation.trec_eval import compute_metrics
    from tqdm import tqdm
    from vllm import LLM
    from vllm.config import PoolerConfig

    work = {name: read_work(name, args.limit) for name in args.datasets}
    max_length = max(item[0]["suggested_max_model_len"] for item in work.values())
    started = perf_counter()
    engine = LLM(
        str(ROOT / "model"),
        task="embed",
        dtype="bfloat16",
        override_pooler_config=PoolerConfig(pooling_type="LAST", normalize=True),
        max_model_len=max_length,
        max_num_batched_tokens=max(max_length, args.batch_tokens),
        max_num_seqs=args.max_seqs,
        enable_prefix_caching=True,
        enforce_eager=True,
        swap_space=0,
    )
    print(f"Engine ready in {perf_counter() - started:.2f}s", flush=True)

    for name, (_, queries, corpus, qrels, candidates) in work.items():
        started = perf_counter()
        backend = engine if args.uncached else make_cache(
            engine, EvalModel.listwise_prompt_template, queries, corpus, candidates,
        )
        model = EvalModel(backend, rank_method="listwise", num_input_docs=PROMPT_DOCUMENTS)
        rankings = {}
        for qid, query in tqdm(queries.items(), desc=name):
            ids = candidates[qid]
            order = model(query, [corpus[doc_id] for doc_id in ids])
            rankings[qid] = [ids[i] for i in order]
        report = {
            "dataset": name,
            "queries": len(queries),
            "cached": not args.uncached,
            "max_seqs": args.max_seqs,
            "max_batched_tokens": max(max_length, args.batch_tokens),
            "seconds": round(perf_counter() - started, 2),
            "candidate_documents": sum(map(len, candidates.values())),
            "unique_document_embeddings": None if args.uncached else len(backend.documents),
            "reranked": compute_metrics(qrels, trec_scores(rankings), k_values=(10, 100)),
            "rankings": rankings,
        }
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "rankings"}), flush=True)


if __name__ == "__main__":
    main()
