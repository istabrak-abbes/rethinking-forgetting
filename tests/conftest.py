import os
import sys
from pathlib import Path

# repo root on path + point at the shared HF cache so the tiny-model
# integration tests can load a real tokenizer offline.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault(
    "HF_HOME", "/network/scratch/i/istabrak.abbes/.cache/huggingface"
)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
