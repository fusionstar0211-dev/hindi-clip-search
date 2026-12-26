"""Clean the training pairs and cache every frozen CLIP embedding once."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from common import *
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPImageProcessor, CLIPTextModelWithProjection, CLIPTokenizer, CLIPVisionModelWithProjection

norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1).cpu()


@torch.no_grad()
def clip_text(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = ctok(texts[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(DEVICE)
        out.append(norm(ctext(**b).text_embeds))
    return torch.cat(out).numpy()


# ---- training pairs
df = pd.read_csv(ROOT / "data/train/flickr8k_hindi.csv", sep=";", index_col=0)
stats = {"raw": len(df)}
df = df.dropna()
df["en"], df["hi"] = df.img_caption.str.strip(), df.hi_translation.str.strip()
df = df[df.hi.str.count(r"[\u0900-\u097F]") >= 0.5 * df.hi.str.replace(r"\s", "", regex=True).str.len()]
df = df[df.hi.str.split().str.len() >= 3]
stats["valid_hindi"] = len(df)
df = df.drop_duplicates("hi").drop_duplicates("en")
stats["deduplicated"] = len(df)
# Translation-quality score: English-Hindi similarity from a multilingual sentence encoder.
st = SentenceTransformer(STUDENT, device=DEVICE)
a, b = (st.encode(df[c].tolist(), batch_size=256, normalize_embeddings=True) for c in ("en", "hi"))
df["sim"] = (a * b).sum(1)
del st
# Split by image, so captions of one photo never cross the split.
imgs = np.random.default_rng(0).permutation(df.img_id.unique())
val = set(imgs[:len(imgs) // 10])
df["split"] = ["val" if i in val else "train" for i in df.img_id]
df = df[["img_id", "en", "hi", "sim", "split"]].reset_index(drop=True)
stats |= {"train": int((df.split == "train").sum()), "val": int((df.split == "val").sum()),
          "sim_quantiles": {str(q): round(float(df.sim.quantile(q)), 3) for q in (.05, .1, .25, .5, .75)}}
df.to_parquet(CACHE / "pairs.parquet")

ctok = CLIPTokenizer.from_pretrained(CLIP)
ctext = CLIPTextModelWithProjection.from_pretrained(CLIP, dtype=torch.float16).to(DEVICE).eval()
np.save(CACHE / "train_en_clip.npy", clip_text(df.en.tolist()))

# ---- Crossmodal-3600: human-written captions, used only for testing
rows = [json.loads(l) for l in open(ROOT / "data/xm3600/captions.jsonl", encoding="utf-8")]
paths = {p.stem: p for p in (ROOT / "data/xm3600/images").rglob("*.jpg")}
test = pd.DataFrame([(i, lang, c) for i, r in enumerate(rows) for lang in ("en", "hi", "bn", "te") for c in r[lang]["caption"]],
                    columns=["img", "lang", "text"])
test.to_parquet(CACHE / "xm_text.parquet")
stats["test_images"], stats["test_captions"] = len(rows), test.lang.value_counts().to_dict()
np.save(CACHE / "xm_clip_text.npy", clip_text(test.text.tolist()))
del ctext

proc = CLIPImageProcessor.from_pretrained(CLIP)
vis = CLIPVisionModelWithProjection.from_pretrained(CLIP, dtype=torch.float16).to(DEVICE).eval()
load = lambda r: proc(Image.open(paths[r["image/key"]]).convert("RGB"), return_tensors="pt")["pixel_values"][0]
out = []
with ThreadPoolExecutor(6) as ex, torch.no_grad():
    for i in range(0, len(rows), 64):
        x = torch.stack(list(ex.map(load, rows[i:i + 64]))).to(DEVICE, torch.float16)
        out.append(norm(vis(pixel_values=x).image_embeds))
np.save(CACHE / "xm_img.npy", torch.cat(out).numpy())
json.dump([str(paths[r["image/key"]].relative_to(ROOT)) for r in rows], open(CACHE / "xm_paths.json", "w"))
json.dump(stats, open(RESULTS / "data_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2))
