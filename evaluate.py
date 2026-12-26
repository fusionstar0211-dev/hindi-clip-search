"""Text-to-image search on Crossmodal-3600, comparing our encoders with two baselines."""
import json

import pandas as pd
from common import *
from sentence_transformers import SentenceTransformer

text = pd.read_parquet(CACHE / "xm_text.parquet")
images = np.load(CACHE / "xm_img.npy")
paths = json.load(open(CACHE / "xm_paths.json"))
clip_text = np.load(CACHE / "xm_clip_text.npy")
LANGS = ["hi", "bn", "te"]
rows, saved = [], {}


def score(name, lang, emb, seed=0):
    target = text.img[text.lang == lang].to_numpy()
    r = ranks(emb, images, target)
    # Captions of one photo are related, so the interval resamples photos, not captions.
    hits = pd.Series(r < 10).groupby(target).agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(hits), (1000, len(hits)))
    boot = hits[pick].sum(1)
    lo, hi = np.percentile(boot[:, 0] / boot[:, 1] * 100, [2.5, 97.5])
    rows.append({"model": name, "seed": seed, "lang": lang, **recall(r), "R@10_low": round(lo, 2), "R@10_high": round(hi, 2),
                 "median_rank": int(np.median(r)) + 1, "captions": len(r)})
    print(rows[-1], flush=True)
    return r


score("CLIP, English captions", "en", clip_text[text.lang == "en"])
for lang in LANGS:
    score("CLIP", lang, clip_text[text.lang == lang])

existing = SentenceTransformer(EXISTING, device=DEVICE)
for lang in LANGS:
    emb = existing.encode(text.text[text.lang == lang].tolist(), batch_size=256, normalize_embeddings=True)
    r = score("Existing multilingual CLIP", lang, emb)
    if lang == "hi":
        saved["existing"] = (r, emb)
del existing

tok = tokenizer()
for ckpt in sorted(CKPT.glob("*_s[0-9].pt")):
    name, seed = ckpt.stem.rsplit("_s", 1)
    model = HindiTextEncoder().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    for lang in LANGS:
        emb = encode(model, tok, text.text[text.lang == lang].tolist())
        r = score(name, lang, emb, int(seed))
        if lang == "hi" and seed == "0":
            saved[name] = (r, emb)
    del model

d = pd.DataFrame(rows)
d.to_csv(RESULTS / "retrieval_runs.csv", index=False)
s = d.groupby(["lang", "model"]).agg(seeds=("seed", "count"), **{k: (k, "mean") for k in ("R@1", "R@5", "R@10", "R@10_low", "R@10_high")},
                                     spread=("R@10", "std"), median_rank=("median_rank", "mean")).round(2).reset_index()
s.to_csv(RESULTS / "retrieval.csv", index=False)
print(s.to_string())

hi = text[text.lang == "hi"].reset_index(drop=True)
words = hi.text.str.split().str.len()
errors = {}
for name, (r, emb) in saved.items():
    worst = np.argsort(-r)[:15]
    top = (emb[worst] @ images.T).argmax(1)
    groups = {"1-5 words": words <= 5, "6-10 words": (words > 5) & (words <= 10), "11+ words": words > 10}
    errors[name] = {
        "R@10_by_caption_length": {k: [round(float((r[m] < 10).mean() * 100), 1), int(m.sum())] for k, m in groups.items()},
        "worst": [{"caption": hi.text[i], "rank": int(r[i]) + 1, "correct": paths[hi.img[i]], "returned": paths[t]} for i, t in zip(worst, top)],
    }
json.dump(errors, open(RESULTS / "errors.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
