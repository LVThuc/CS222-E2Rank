import json
import random
from pathlib import Path

import pyarrow.parquet as pq

rows = pq.read_table("data/dev.parquet").to_pylist()
rng = random.Random(42)
docs = set()
questions = []
for row in rng.sample(rows, 200):
    passages = json.loads(row["context"])
    gold = sorted({title for title, _ in json.loads(row["supporting_facts"])})
    assert set(gold) <= {title for title, _ in passages}
    docs.update((title, " ".join(sentences)) for title, sentences in passages)
    questions.append(
        {
            "id": row["_id"],
            "question": row["question"],
            "answer": row["answer"],
            "type": row["type"],
            "gold": gold,
        }
    )
assert len({q["id"] for q in questions}) == 200
docs = sorted(docs)
for name, values in [("docs", docs), ("questions", questions)]:
    Path("data", name + ".json").write_text(json.dumps(values, ensure_ascii=False))
print(len(rows), len(questions), len(docs))
