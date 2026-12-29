"""
Score paragraphs with Mformer (Nguyen et al., 2024, ICWSM; https://doi.org/10.1609/icwsm.v18i1.31378).

Mformer is five separate binary classifiers, one per moral foundation (authority, care,
fairness, loyalty, sanctity; virtue and vice are merged), each fine-tuned from RoBERTa-base
on Twitter (MFTC), news (eMFD data) and Reddit (MFRC). The weights are on Hugging Face as
joshnguyen/mformer-<foundation> (MIT license). Inference follows the authors' own demo
(Hugging Face Space joshnguyen/mformer, app.py): one shared tokenizer, softmax over the two
classes, score = probability of class 1. Texts are truncated at 512 tokens, as in the paper.

Our five foundations map one-to-one onto Mformer's, so no merging is needed. Moral rhetoric is
left to against_conventional.ipynb, which takes the max over the five foundations.

    pip install torch transformers huggingface_hub pandas
    python mformer_scores.py                       # data/test_full.csv -> runs/against_conventional/mformer_test_full_scores.csv
    python mformer_scores.py IN.csv OUT.csv        # any other dataset

Runs on a CPU; uses a GPU if one is available. The first run downloads five checkpoints
(about 500 MB each, ~2.5 GB in total) to ~/.cache/huggingface (set HF_HOME to change this).
"""
import os
import sys
import pandas as pd
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FOUNDATIONS = ["care", "fairness", "loyalty", "authority", "sanctity"]
MAX_LEN = 512
BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(repo):
    """Load one Mformer classifier.

    The repos hold the weights as pytorch_model.bin, which recent transformers will only read with
    torch >= 2.6. Where torch cannot be upgraded (e.g. Intel Macs, where the newest torch is 2.2.2),
    fall back to the safetensors copy that Hugging Face's conversion bot posted as a pull request
    on the repo: same weights, a format that needs no torch.load.
    """
    try:
        return AutoModelForSequenceClassification.from_pretrained(repo)
    except ValueError as e:
        if "torch.load" not in str(e):
            raise
        prs = [d for d in HfApi().get_repo_discussions(repo, discussion_type="pull_request")
               if "safetensors" in d.title.lower()]
        if not prs:
            raise RuntimeError(f"{repo}: needs torch >= 2.6 and has no safetensors copy; "
                               "run this script on Colab or Roar instead") from e
        rev = f"refs/pr/{prs[0].num}"
        print(f"  torch < 2.6: loading {repo} from its safetensors copy ({rev})")
        return AutoModelForSequenceClassification.from_pretrained(repo, revision=rev, use_safetensors=True)


DEFAULT_IN = "data/test_full.csv"
DEFAULT_OUT = "runs/against_conventional/mformer_test_full_scores.csv"


def main(inp=DEFAULT_IN, out=DEFAULT_OUT):
    data = pd.read_csv(inp)[["para_id", "text"]]
    tok = AutoTokenizer.from_pretrained("joshnguyen/mformer-authority")   # shared, as in the authors' demo
    n_long = sum(len(tok(t)["input_ids"]) > MAX_LEN for t in data["text"])
    print(f"{len(data)} paragraphs on {DEVICE}; {n_long} truncated at {MAX_LEN} tokens")

    scores = pd.DataFrame({"para_id": data["para_id"]})
    texts = list(data["text"])
    for f in FOUNDATIONS:
        model = load_model(f"joshnguyen/mformer-{f}").to(DEVICE).eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), BATCH):
                enc = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=MAX_LEN,
                          return_tensors="pt").to(DEVICE)
                probs.append(torch.softmax(model(**enc).logits, dim=1)[:, 1].cpu())
        scores[f"prob_{f}"] = torch.cat(probs).numpy()
        print(f"  {f} done")
        del model

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    scores.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])   # no arguments: the defaults above
