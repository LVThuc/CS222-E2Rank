import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

docs = json.loads(Path("data/docs.json").read_text())
texts = [title + "\n" + body for title, body in docs]


class Encoder:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        path = "models/" + name
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.model = (
            AutoModel.from_pretrained(
                path,
                torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
                local_files_only=True,
            )
            .eval()
            .to(device)
        )

    @torch.inference_mode()
    def encode(self, strings):
        tokens = self.tokenizer(
            strings,
            padding=True,
            truncation=True,
            max_length=512 if self.name == "e5" else 32768,
            return_tensors="pt",
        ).to(self.device)
        states = self.model(**tokens).last_hidden_state.float()
        mask = tokens.attention_mask
        if self.name == "e5":
            reps = (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        else:
            reps = states[torch.arange(len(strings)), mask.sum(1) - 1]
        return torch.nn.functional.normalize(reps, dim=-1).cpu()
