import json
import sys
from pathlib import Path
import pyarrow.parquet as pq

path = Path("data")
corpus = set()
for batch in pq.ParquetFile("data/dev.parquet").iter_batches(512, columns=["context"]):
    for record in batch.column(0).to_pylist():
        corpus.update((title, " ".join(sentences)) for title, sentences in json.loads(record))
assert len(corpus) == 56687
ordered = sorted(corpus)
assert all(set(q["gold"]) <= {title for title, _ in corpus} for q in json.loads((path/"questions.json").read_text()))
(path/"docs.json").write_text(json.dumps(ordered,ensure_ascii=False))
del corpus
from vectors import Encoder, texts
import torch
name = sys.argv[1]
encoder = Encoder(name,"cpu")
encoder.model.to("cuda")
encoder.device = "cuda"
vectors = torch.empty(len(texts), encoder.model.config.hidden_size)
order = sorted(range(len(texts)),key=lambda i:(len(texts[i]),i))
print(name,"remaining",len(order),flush=True)
for start in range(0,len(order),360):
    ids=order[start:start+360]
    shard=path/f"{name}-{start}.pt"
    if shard.exists():
        vectors[ids]=torch.load(shard,weights_only=True)
        continue
    batch_size = 48 if len(texts[ids[-1]]) < 1400 else 12
    for i in range(0,len(ids),batch_size):
        group=ids[i:i+batch_size]
        batch=["passage: "+texts[j] if name=="e5" else texts[j]+"<|endoftext|>" for j in group]
        vectors[group]=encoder.encode(batch)
    assert torch.allclose(vectors[ids].norm(dim=1),torch.ones(len(ids)),atol=1e-5)
    torch.save(vectors[ids],shard.with_suffix(".tmp"))
    shard.with_suffix(".tmp").replace(shard)
    print(name,start+len(ids),len(order),flush=True)
assert torch.allclose(vectors.norm(dim=1),torch.ones(len(texts)),atol=1e-5)
torch.save(vectors,path/f"{name}.tmp")
(path/f"{name}.tmp").replace(path/f"{name}.pt")
