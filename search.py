"""Search the test photos with Hindi text. Example: python search.py "समुद्र के किनारे सूर्यास्त" """
import argparse
import json

import matplotlib
from common import *

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("query", nargs="+")
p.add_argument("--model", default="clean_contrastive_s0")
p.add_argument("--out", default="results/search.png")
a = p.parse_args()

model = HindiTextEncoder().to(DEVICE)
model.load_state_dict(torch.load(CKPT / f"{a.model}.pt", map_location=DEVICE, weights_only=True))
scores = encode(model, tokenizer(), a.query) @ np.load(CACHE / "xm_img.npy").T
paths = json.load(open(CACHE / "xm_paths.json"))

plt.rcParams["font.family"] = ["Nirmala UI", "DejaVu Sans"]
fig, axes = plt.subplots(len(a.query), 5, figsize=(13, 3.1 * len(a.query)), squeeze=False)
for q, s, row in zip(a.query, scores, axes):
    for ax, i in zip(row, np.argsort(-s)[:5]):
        ax.imshow(Image.open(ROOT / paths[i]).convert("RGB"))
        ax.set_title(f"{s[i]:.2f}", fontsize=9)
        ax.axis("off")
        print(f"{s[i]:.3f}  {paths[i]}")
    row[0].text(0, 1.18, q, transform=row[0].transAxes, fontsize=14)
fig.tight_layout(h_pad=3)
fig.savefig(ROOT / a.out, dpi=90)
print("saved", a.out)
