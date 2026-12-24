import argparse
import collections
import json
import os
import re
import string
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from vectors import Encoder, docs, texts

questions = json.loads(Path("data/questions.json").read_text())
modes = ("e5", "e2", "self")
prompt_template = """Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}
"""


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(prediction, gold):
    a, b = normalized(prediction), normalized(gold)
    common = sum((collections.Counter(a) & collections.Counter(b)).values())
    return {"em": int(a == b), "f1": 2 * common / max(1, len(a) + len(b))}


class Retriever:
    def __init__(self, name, device):
        self.encoder = Encoder(name, device)
        self.index = torch.load(f"data/{name}.pt", weights_only=True)
        assert self.index.shape == (len(docs), self.encoder.model.config.hidden_size)

    def search(self, query, mode):
        start = perf_counter()
        if mode == "e5":
            text = "query: " + query
        else:
            text = (
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
                + query
                + "<|endoftext|>"
            )
        embedding = self.encoder.encode([text])[0]
        ids = (self.index @ embedding).topk(100).indices
        before = ids.tolist()
        middle = perf_counter()
        if mode == "self":
            passages = "\n".join(
                f"[{n}] {texts[i]}" for n, i in enumerate(before[:20], 1)
            )
            content = f"Given a web search query and some relevant documents, rerank the documents that answer the query:\nDocuments:\n{passages}\nSearch Query: {query}"
            prompt = self.encoder.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            refined = self.encoder.encode([prompt])[0]
            ids = ids[(self.index[ids] @ refined).argsort(descending=True)]
        final = ids.tolist()
        end = perf_counter()
        snippets = "".join(
            f"Doc {n}(Title: {docs[i][0]}) {docs[i][1]}\n"
            for n, i in enumerate(final[:3], 1)
        )
        return snippets, {
            "query": query,
            "initial": before,
            "final": final,
            "retrieval_seconds": middle - start,
            "rerank_seconds": end - middle if mode == "self" else 0.0,
        }


class StopSearch(StoppingCriteria):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        return "</search>" in self.tokenizer.decode(input_ids[0, -8:].tolist())


def single(question, mode, retriever, generate, tokenizer):
    started = perf_counter()
    q = question["question"].strip()
    prompt = prompt_template.format(question=q if q.endswith("?") else q + "?")
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    searches, outputs = [], []
    answer, status, count = "", "search_limit", 0
    for turn in range(5):
        text, generated = generate(prompt)
        count += generated
        outputs.append(text)
        found = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        if found:
            answer, status = found[1].strip(), "answer"
            break
        call = re.search(r"<search>(.*?)</search>", text, re.DOTALL)
        if not call or not call[1].strip():
            status = "missing_answer"
            break
        if turn == 4:
            break
        snippets, trace = retriever.search(call[1].strip(), mode)
        searches.append(trace)
        prompt += f"\n\n{text}<information>{snippets}</information>\n\n"
    elapsed = perf_counter() - started
    titles = {docs[i][0] for trace in searches for i in trace["final"][:3]}
    return dict(
        id=question["id"],
        mode=mode,
        status=status,
        answer=answer,
        gold=question["answer"],
        seconds=elapsed,
        generated_tokens=count,
        searches=searches,
        outputs=outputs,
        evidence_recall=len(titles.intersection(question["gold"]))
        / len(question["gold"]),
        **score(answer, question["answer"]),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200, choices=range(1, 201))
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    folder = Path(args.output)
    folder.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("models/agent", local_files_only=True)
    agent = AutoModelForCausalLM.from_pretrained(
        "models/agent",
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()
    stopping = StoppingCriteriaList([StopSearch(tok)])

    @torch.inference_mode()
    def generate(prompt):
        ids = tok(prompt, return_tensors="pt").to("cuda")
        answer = agent.generate(
            **ids,
            max_new_tokens=1024,
            do_sample=False,
            stopping_criteria=stopping,
            pad_token_id=tok.eos_token_id,
            eos_token_id=[151645, 151643],
        )
        generated = answer[0, ids.input_ids.shape[1] :].tolist()
        return tok.decode(generated, skip_special_tokens=True), len(generated)

    for name in ("e5", "e2"):
        retriever = Retriever(name, "cuda")
        for mode in ["e5"] if name == "e5" else ["e2", "self"]:
            path = folder / f"{mode}.jsonl"
            rows = []
            with path.open("a+b") as f:
                f.seek(0)
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        f.truncate(f.tell() - len(line))
                        break
                    row = json.loads(line)
                    assert (
                        row["id"] == questions[len(rows)]["id"] and row["mode"] == mode
                    )
                    rows.append(row)
                if len(rows) < args.limit:
                    agent(
                        **tok("What is the capital of France?", return_tensors="pt").to(
                            "cuda"
                        )
                    )
                    retriever.search("capital of France", mode)
                for q in questions[len(rows) : args.limit]:
                    row = single(q, mode, retriever, generate, tok)
                    f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                    f.flush()
                    os.fsync(f.fileno())
                    rows.append(row)
                    print(
                        mode,
                        len(rows),
                        row["status"],
                        round(row["seconds"], 2),
                        flush=True,
                    )
            metrics = {
                key: mean(row[key] for row in rows)
                for key in [
                    "em",
                    "f1",
                    "seconds",
                    "generated_tokens",
                    "evidence_recall",
                ]
            }
            metrics.update(
                queries=len(rows), searches=mean(len(row["searches"]) for row in rows)
            )
            (folder / f"{mode}-summary.json").write_text(json.dumps(metrics, indent=2))
        del retriever
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
