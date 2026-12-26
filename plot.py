"""Bar chart of Hindi R@10 from results/retrieval.csv."""
import matplotlib
import pandas as pd
from common import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"CLIP": "CLIP (no Hindi training)", "raw_distill": "Ours: uncleaned data, distillation",
         "clean_distill": "Ours: cleaned data, distillation", "clean_contrastive": "Ours: cleaned data, contrastive",
         "raw_contrastive": "Ours: uncleaned data, contrastive"}
d = pd.read_csv(RESULTS / "retrieval.csv")
d = d[(d.lang == "hi") & (d.model.isin(NAMES) | (d.model == "Existing multilingual CLIP"))].sort_values("R@10")
ours = d.model.str.startswith(("raw_", "clean_"))

fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="white")
ax.barh([NAMES.get(m, m) for m in d.model], d["R@10"], height=0.5, color=["#2a78d6" if o else "#a3a29c" for o in ours],
        xerr=[d["R@10"] - d["R@10_low"], d["R@10_high"] - d["R@10"]], error_kw={"ecolor": "#52514e", "elinewidth": 1})
for y, (v, hi) in enumerate(zip(d["R@10"], d["R@10_high"])):
    ax.text(hi + 1, y, f"{v:.2f}%", va="center", color="#0b0b0b")
ax.set_xlim(0, 100)
ax.set_xlabel("Hindi captions with the right photo in the top 10 (%), out of 3,600 photos")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
fig.tight_layout()
fig.savefig(RESULTS / "hindi_recall.png", dpi=150)
