"""
Score paragraphs with MoralBERT (Preniqi et al., 2024; https://github.com/vjosapreniqi/MoralBERT).

MoralBERT is ten separate binary classifiers, one per virtue or vice (care, harm, fairness,
cheating, loyalty, betrayal, authority, subversion, purity, degradation), each fine-tuned from
bert-base-uncased on Twitter, Reddit and Facebook posts. The weights are on Hugging Face as
vjosap/moralBERT-predict-<label>-in-text. The model class and preprocessing below are copied
from the authors' notebook MoralBert/Predict_mft_scores_from_the_MoralBERT_weights.ipynb.

Our codebook has no virtue/vice split, so each foundation's score is the larger of its virtue
and vice probabilities (e.g. care = max(care, harm)). Moral rhetoric is left to
against_conventional.ipynb, which takes the max over the five foundations.

    pip install torch transformers huggingface_hub pandas
    python moralbert_scores.py                       # data/test_full.csv -> runs/against_conventional/moralbert_test_full_scores.csv
    python moralbert_scores.py IN.csv OUT.csv        # any other dataset

Runs on a CPU (about 110M parameters per model). Needs internet the first time to download
the eleven checkpoints (bert-base-uncased + 10 classifiers); on Roar, run it once on a login
node, or set HF_HOME to a folder you have already downloaded them to.
"""
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoModel, AutoTokenizer

MAX_LEN = 512          # BERT's maximum; the authors trained with 150, so inputs past 150 tokens are longer than any training text
BATCH = 32
PAIRS = {"care": ("care", "harm"), "fairness": ("fairness", "cheating"),
         "loyalty": ("loyalty", "betrayal"), "authority": ("authority", "subversion"),
         "sanctity": ("purity", "degradation")}


class MyModel(nn.Module, PyTorchModelHubMixin):      # as in the authors' notebook
    def __init__(self, bert_model, moral_label=2):
        super().__init__()
        self.bert = bert_model
        self.invariant_trans = nn.Linear(768, 768)
        self.moral_classification = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, moral_label))

    def forward(self, input_ids, token_type_ids, attention_mask):
        pooled = self.bert(input_ids, token_type_ids=token_type_ids,
                           attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.moral_classification(self.invariant_trans(pooled))


DEFAULT_IN = "data/test_full.csv"
DEFAULT_OUT = "runs/against_conventional/moralbert_test_full_scores.csv"


def main(inp=DEFAULT_IN, out=DEFAULT_OUT):
    data = pd.read_csv(inp)[["para_id", "text"]]
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    n_long = sum(len(tok(t)["input_ids"]) > MAX_LEN for t in data["text"])
    n_over150 = sum(len(tok(t)["input_ids"]) > 150 for t in data["text"])
    print(f"{len(data)} paragraphs; {n_over150} longer than the 150-token training length; {n_long} truncated at {MAX_LEN}")
    enc = tok(list(data["text"]), max_length=MAX_LEN, padding="longest", truncation=True,
              return_token_type_ids=True, return_tensors="pt")

    scores = pd.DataFrame({"para_id": data["para_id"]})
    for label in [l for pair in PAIRS.values() for l in pair]:
        # a fresh copy of bert-base-uncased for each classifier, as each checkpoint holds its own BERT weights
        model = MyModel.from_pretrained(f"vjosap/moralBERT-predict-{label}-in-text",
                                        bert_model=AutoModel.from_pretrained("bert-base-uncased")).eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(data), BATCH):
                batch = {k: v[i:i + BATCH] for k, v in enc.items()}
                probs.append(F.softmax(model(**batch), dim=1)[:, 1])
        scores[f"raw_{label}"] = torch.cat(probs).numpy()
        print(f"  {label} done")

    for f, (virtue, vice) in PAIRS.items():
        scores[f"prob_{f}"] = scores[[f"raw_{virtue}", f"raw_{vice}"]].max(axis=1)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    scores.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])   # no arguments: the defaults above
