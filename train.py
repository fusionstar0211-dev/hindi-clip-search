"""Train one Hindi text encoder. Example: python train.py --name clean_distill --min-sim 0.7"""
import argparse
import json
import time

import pandas as pd
from common import *

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--loss", choices=["distill", "contrastive"], default="distill")
p.add_argument("--min-sim", type=float, default=-1.0)
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
pairs = pd.read_parquet(CACHE / "pairs.parquet")
target = torch.from_numpy(np.load(CACHE / "train_en_clip.npy"))
train = np.flatnonzero((pairs.split == "train") & (pairs.sim >= a.min_sim))
val = np.flatnonzero((pairs.split == "val") & (pairs.sim >= 0.7))
hindi = pairs.hi.tolist()

tok, model = tokenizer(), HindiTextEncoder().to(DEVICE)
log_scale = nn.Parameter(torch.tensor(20.0, device=DEVICE).log())
head = [*model.proj.parameters(), log_scale]
body = [q for q in model.backbone.parameters() if q.requires_grad]
# The new linear layer starts from random weights, so it gets a higher learning rate.
opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr * 10], total_steps=a.steps, pct_start=0.1)


def batches():
    while True:
        order = rng.permutation(train)
        for i in range(0, len(order) - a.bs + 1, a.bs):
            yield order[i:i + a.bs]


def val_recall():
    return recall(ranks(encode(model, tok, [hindi[i] for i in val]), target[val].numpy(), np.arange(len(val))))


print(f"{a.name}: loss={a.loss} pairs={len(train)} val={len(val)} steps={a.steps} seed={a.seed}", flush=True)
history, t0, stream = [], time.time(), batches()
for step in range(1, a.steps + 1):
    model.train()
    idx = next(stream)
    b = tok([hindi[i] for i in idx], padding=True, truncation=True, max_length=48, return_tensors="pt").to(DEVICE)
    y = target[idx].to(DEVICE)
    x = model(b["input_ids"], b["attention_mask"])
    if a.loss == "distill":
        loss = (1 - (x * y).sum(-1)).mean()
    else:
        logits = log_scale.exp().clamp(max=100) * x.float() @ y.T
        labels = torch.arange(len(idx), device=DEVICE)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_([*body, *head], 1.0)
    opt.step()
    sched.step()
    if step % max(1, a.steps // 5) == 0:
        history.append({"step": step, "loss": round(loss.item(), 4), **val_recall(), "sec": round(time.time() - t0)})
        print(history[-1], flush=True)

torch.save(model.state_dict(), CKPT / f"{a.name}.pt")
json.dump({"args": vars(a), "train_pairs": len(train), "history": history,
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if DEVICE == "cuda" else None},
          open(RESULTS / f"train_{a.name}.json", "w"), indent=2)
