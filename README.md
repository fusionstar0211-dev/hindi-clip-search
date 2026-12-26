# Cross-Lingual Image Retrieval for Hindi

Type a Hindi sentence and get the photos that match it. CLIP does this well in English and fails in Hindi, so this project trains a small Hindi text encoder that plugs into CLIP's existing image encoder. It trains on a laptop with a 4 GB GPU in 9 to 26 minutes per model.

## Results

The test is Crossmodal-3600: 8,503 Hindi captions written by people, searched against 3,600 photos. R@10 is how often the right photo is in the first ten results. Random guessing scores 0.28%.

| Model | R@1 | R@5 | R@10 | 95% interval for R@10 |
|---|---|---|---|---|
| CLIP ViT-B/32, Hindi captions | 0.05 | 0.16 | 0.26 | 0.14 to 0.40 |
| Existing multilingual CLIP | 7.79 | 19.92 | 27.87 | 26.64 to 29.00 |
| Ours, uncleaned data, distillation | 4.73 | 12.87 | 18.60 | 17.52 to 19.67 |
| Ours, cleaned data, distillation | 5.33 | 14.54 | 20.85 | 19.74 to 21.92 |
| Ours, uncleaned data, contrastive | 9.03 | 22.13 | 30.45 | 29.20 to 31.64 |
| **Ours, cleaned data, contrastive** | **9.66** | **23.63** | **32.23** | 30.92 to 33.46 |
| CLIP ViT-B/32, English captions | 39.32 | 67.57 | 76.93 | 75.78 to 78.00 |

Our rows are averages over three random seeds. The existing model is [`clip-ViT-B-32-multilingual-v1`](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), which covers more than 50 languages, including Hindi.

![Hindi R@10 for each model](results/hindi_recall.png)

- The loss mattered most. Contrastive training beat plain distillation by 11 to 12 points.
- Dropping badly translated captions added about 2 points in Hindi, even though it removed 28% of the training pairs. All three seeds agree.
- The encoder never saw Bengali or Telugu in training, yet reaches 9.58% R@10 in Bengali and 11.59% in Telugu, against 1.42% and 0.69% for the existing multilingual CLIP. That model's language list does not include either one. Cleaning did not help here: the uncleaned version scored slightly higher in both.

## How it works

1. CLIP's text encoder turns the English half of each caption pair into a 512-number vector. This is saved once.
2. A multilingual MiniLM, plus one linear layer, learns to produce the same vector from the Hindi half.
3. CLIP already puts English captions near matching photos, so the Hindi captions land there too. No photos are used in training.

The training pairs are Flickr8k captions machine-translated to Hindi: 40,460 to begin with, 39,760 after removing non-Hindi lines and duplicates. The cleaned set keeps pairs whose Hindi and English similarity is at least 0.7, leaving 25,622 for training.

Two losses are compared. Distillation pulls each Hindi vector towards its own English vector. Contrastive also pushes it away from the other 127 in the batch.

## Run it

You need Python 3 and, for training, an NVIDIA GPU with 4 GB. The commands are for Git Bash or Linux.

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux: source .venv/bin/activate
pip install -r requirements.txt      # on Windows, get the CUDA build of torch from pytorch.org
export PYTHONUTF8=1 PY=python

mkdir -p data/train data/xm3600/images logs
curl -L -o data/train/flickr8k_hindi.csv https://huggingface.co/datasets/ArefaMuzaffar/flickr8k_hindi_captions/resolve/main/flickr8k_hindi.csv
curl -L -o data/xm3600/captions.zip https://google.github.io/crossmodal-3600/web-data/captions.zip
curl -L -o data/xm3600/images.tgz https://open-images-dataset.s3.amazonaws.com/crossmodal-3600/images.tgz
unzip data/xm3600/captions.zip -d data/xm3600
tar xzf data/xm3600/images.tgz -C data/xm3600/images

python prepare.py     # clean the data, cache CLIP vectors
bash run_all.sh       # 12 training runs, about 3 hours on a Quadro T1000
python evaluate.py    # writes results/retrieval.csv
python plot.py
python search.py "समुद्र के किनारे सूर्यास्त"     # saves results/search.png
```

`search.py` draws its Hindi titles with the Nirmala UI font that comes with Windows. On Linux, change the font name in the script to an installed Devanagari font.

## Limits

- 32% is far from the 77% CLIP gets from English captions of the same photos.
- The worst misses are photos of printed or handwritten text, vague captions such as "close view of a modern device", and misspelled Hindi.
- On captions of five words or fewer it scores 19.3%, below the existing model's 25.9%. Only 135 captions are that short, so this is a rough figure.
- The training captions are machine translations of one dataset, mostly about people, dogs and outdoor sport.
- The similarity filter uses the same MiniLM that is later trained, so it can drop good captions that MiniLM does not understand.
- Every run has 1,000 steps, so the uncleaned runs pass over their larger dataset fewer times (3.6 against 5).

## Sources

- CLIP: Radford et al., 2021, [arXiv 2103.00020](https://arxiv.org/abs/2103.00020)
- Teaching a multilingual student from an English teacher: Reimers and Gurevych, 2020, [arXiv 2004.09813](https://arxiv.org/abs/2004.09813)
- Crossmodal-3600: Thapliyal et al., 2022, [arXiv 2205.12522](https://arxiv.org/abs/2205.12522)
- Training captions: [ArefaMuzaffar/flickr8k_hindi_captions](https://huggingface.co/datasets/ArefaMuzaffar/flickr8k_hindi_captions)
