"""Shared paths, models and metrics."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

CLIP = "openai/clip-vit-base-patch32"
STUDENT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXISTING = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
CACHE, RESULTS, CKPT = ROOT / "cache", ROOT / "results", ROOT / "checkpoints"
for d in (CACHE, RESULTS, CKPT):
    d.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HindiTextEncoder(nn.Module):
    """Multilingual MiniLM + a linear layer into CLIP's 512-d space."""

    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(STUDENT, dtype=torch.float32)
        self.proj = nn.Linear(self.backbone.config.hidden_size, 512)
        # The 250k-word embedding table is most of the model; freezing it fits 4 GB.
        self.backbone.embeddings.word_embeddings.weight.requires_grad = False

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1)
        return F.normalize(self.proj(pooled).float(), dim=-1)


def tokenizer():
    return AutoTokenizer.from_pretrained(STUDENT)


@torch.no_grad()
def encode(model, tok, texts, bs=256):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=48, return_tensors="pt").to(DEVICE)
        out.append(model(b["input_ids"], b["attention_mask"]).cpu())
    return torch.cat(out).numpy()


def ranks(query, gallery, target):
    """0-based rank of the correct gallery item for every query."""
    s = query @ gallery.T
    return (s > s[np.arange(len(s)), target][:, None]).sum(1)


def recall(r):
    return {f"R@{k}": round(float((r < k).mean() * 100), 2) for k in (1, 5, 10)}
