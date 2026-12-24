"""Evaluate Vietnamese reranking with BM25 and the upstream E2Rank EvalModel."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
DATASETS = ("VieQuADRetrieval", "VixSTORY", "ViHERMES")
TOP_K = 100
PROMPT_DOCUMENTS = 20


def configure_workspace():
    cache = ROOT / "cache"
    directories = {
        "XDG_CACHE_HOME": cache,
        "HF_HOME": cache / "huggingface",
        "VLLM_CACHE_ROOT": cache / "vllm",
        "TRITON_CACHE_DIR": cache / "triton",
        "TORCH_HOME": cache / "torch",
        "CUDA_CACHE_PATH": cache / "cuda",
        "TMPDIR": ROOT / "tmp",
    }
    for key, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_USE_V1="0")
    sys.path[:0] = [str(ROOT / "E2Rank/src"), str(ROOT / "llm4ranking/src")]


def load_inputs(name):
    from pyarrow.parquet import read_table

    root = ROOT / "data" / name
    qrels = defaultdict(dict)
    if name == "VieQuADRetrieval":
        queries = {
            str(row["id"]): row["text"]
            for row in read_table(next((root / "queries").glob("*.parquet"))).to_pylist()
        }
        corpus = {
            str(row["id"]): "\n".join(filter(None, (row["title"], row["text"])))
            for row in read_table(next((root / "corpus").glob("*.parquet"))).to_pylist()
        }
        for row in read_table(next((root / "qrels").glob("*.parquet"))).to_pylist():
            qrels[str(row["query-id"])][str(row["corpus-id"])] = int(row["score"])
    else:
        queries = {}
        for row in read_table(root / "data/test.parquet", columns=["id", "question", "context_ids"]).to_pylist():
            query_id = str(row["id"])
            queries[query_id] = row["question"]
            qrels[query_id] = dict.fromkeys(map(str, row["context_ids"]), 1)

        corpus = {}
        for row in read_table(root / "corpus/corpus.parquet").to_pylist():
            corpus[str(row["context_id"])] = "\n".join(filter(None, (row.get("title"), row["text"])))

    if queries.keys() != qrels.keys() or any(not rel.keys() <= corpus.keys() for rel in qrels.values()):
        raise ValueError(f"{name}: query, corpus and relevance IDs do not align")
    return queries, corpus, dict(qrels)


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def bm25_candidates(queries, corpus):
    import numpy as np
    from rank_bm25 import BM25Okapi

    # Stable order makes zero-score ties reproducible.
    ids = sorted(corpus)
    index = BM25Okapi([words(corpus[doc_id]) for doc_id in ids])
    return {
        qid: [ids[i] for i in np.argsort(-index.get_scores(words(query)), kind="stable")[:TOP_K]]
        for qid, query in queries.items()
    }


def count_longest_query_prompt(tokenizer, template, queries, texts, candidates):
    longest = 0
    prompts = []
    for query_id, query in queries.items():
        prompt = template.format(
            query=query,
            documents="\n".join(
                f"[{i}] {texts[doc_id]}"
                for i, doc_id in enumerate(candidates[query_id][:PROMPT_DOCUMENTS], 1)
            ),
        )
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ))
        if len(prompts) == 32:
            longest = max(longest, *tokenizer(prompts, return_length=True, verbose=False)["length"])
            prompts.clear()
    if prompts:
        longest = max(longest, *tokenizer(prompts, return_length=True, verbose=False)["length"])
    return longest


def trec_scores(rankings):
    return {
        qid: {doc_id: TOP_K - rank for rank, doc_id in enumerate(order)}
        for qid, order in rankings.items()
    }


def preparation_key(name):
    folders = [ROOT / "data" / name, ROOT / "model"]
    files = [
        path for folder in folders for path in folder.rglob("*")
        if path.is_file() and path.suffix in {".parquet", ".json", ".jinja"}
    ]
    files.extend([Path(__file__), ROOT / "E2Rank/src/eval.py"])
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare(name, queries, corpus, qrels, total_queries):
    from eval import EvalModel
    from llm4ranking.evaluation.trec_eval import compute_metrics
    from transformers import AutoConfig, AutoTokenizer

    candidates = bm25_candidates(queries, corpus)
    model_path = ROOT / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    candidate_ids = {doc_id for order in candidates.values() for doc_id in order}
    # Preflight mirrors the upstream 1,024-word cap. EvalModel applies it itself during ranking.
    texts = {doc_id: " ".join(corpus[doc_id].split()[:1024]) for doc_id in candidate_ids}
    doc_inputs = [text + "<|endoftext|>" for text in texts.values()]
    longest_doc = max(tokenizer(doc_inputs, return_length=True, verbose=False)["length"])
    longest_prompt = count_longest_query_prompt(
        tokenizer, EvalModel.listwise_prompt_template, queries, texts, candidates
    )
    max_length = ((max(longest_doc, longest_prompt) + 255) // 256) * 256
    model_limit = AutoConfig.from_pretrained(model_path, local_files_only=True).max_position_embeddings

    report = {
        "dataset": name,
        "queries": len(queries),
        "total_queries": total_queries,
        "documents": len(corpus),
        "candidate_depth": TOP_K,
        "prompt_documents": PROMPT_DOCUMENTS,
        "longest_document_tokens": longest_doc,
        "longest_query_prompt_tokens": longest_prompt,
        "suggested_max_model_len": max_length,
        "checkpoint_context_limit": model_limit,
        "bm25": compute_metrics(qrels, trec_scores(candidates), k_values=(10, 100)),
    }
    return report, candidates


def evaluate(name, args):
    queries, corpus, qrels = load_inputs(name)
    total_queries = len(queries)
    if args.limit is not None:
        queries = dict(list(queries.items())[:args.limit])
        qrels = {qid: qrels[qid] for qid in queries}
    suffix = f"-sample{args.limit}" if args.limit is not None else ""
    prepared = ROOT / "prepared" / f"{name}{suffix}.json"
    key = preparation_key(name)
    cached = json.loads(prepared.read_text()) if prepared.is_file() else {}
    if cached.get("key") == key:
        report, candidates = cached["report"], cached["candidates"]
    else:
        report, candidates = prepare(name, queries, corpus, qrels, total_queries)
        prepared.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=prepared.parent, suffix=".part", delete=False, encoding="utf-8"
        ) as handle:
            json.dump({"key": key, "report": report, "candidates": candidates}, handle)
        Path(handle.name).replace(prepared)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not args.run:
        return
    max_length = report["suggested_max_model_len"]
    model_limit = report["checkpoint_context_limit"]
    if max_length > model_limit:
        raise RuntimeError(f"{name}: requires {max_length} tokens, checkpoint supports {model_limit}")

    from eval import EvalModel
    from llm4ranking.evaluation.trec_eval import compute_metrics
    from tqdm import tqdm
    from vllm import LLM
    from vllm.config import PoolerConfig

    engine = LLM(
        str(ROOT / "model"),
        task="embed",
        dtype="bfloat16",
        override_pooler_config=PoolerConfig(pooling_type="LAST", normalize=True),
        max_model_len=max_length,
        max_num_batched_tokens=max_length,
        max_num_seqs=8,
        enable_prefix_caching=True,
        enforce_eager=True,
        swap_space=0,
    )
    model = EvalModel(engine, rank_method="listwise", num_input_docs=PROMPT_DOCUMENTS)
    rankings = {}
    for qid, query in tqdm(queries.items(), desc=name):
        ids = candidates[qid]
        order = model(query, [corpus[doc_id] for doc_id in ids])
        rankings[qid] = [ids[i] for i in order]

    report["reranked"] = compute_metrics(qrels, trec_scores(rankings), k_values=(10, 100))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    output = ROOT / "results" / f"{name}{suffix}.jsonl"
    output.parent.mkdir(exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--limit", type=int, help="Use only this many queries for a smoke test")
    parser.add_argument("--run", action="store_true", help="Run E2Rank on GPU after the CPU preflight")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    configure_workspace()
    evaluate(args.dataset, args)


if __name__ == "__main__":
    main()
