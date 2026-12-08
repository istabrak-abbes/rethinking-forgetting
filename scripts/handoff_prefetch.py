"""Download every model and dataset the handoff experiments need (run once, online).

Requires a Hugging Face login with access to meta-llama/Llama-3.2-3B (gated):
    huggingface-cli login        # or: hf auth login
Then run the experiments offline (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1).
"""
from datasets import load_dataset
from huggingface_hub import snapshot_download

MODELS = ["meta-llama/Llama-3.2-3B"]
DATASETS = [
    ("rajpurkar/squad_v2", None, "validation"),        # the facts (A, B, C)
    ("dbpedia_14", None, "test"),                       # DBpedia interference
    ("tatsu-lab/alpaca", None, "train"),                # Alpaca interference (dose sweep)
    ("Salesforce/wikitext", "wikitext-103-raw-v1", "validation"),   # content-free restorer
    ("google-research-datasets/nq_open", None, "validation"),        # cross-domain restorer
]

for m in MODELS:
    print("model", m, snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
for path, cfg, split in DATASETS:
    ds = load_dataset(path, cfg, split=split) if cfg else load_dataset(path, split=split)
    print("dataset", path, split, len(ds))
print("prefetch complete")
