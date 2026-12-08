#!/bin/bash
# Shared environment for all SLURM jobs. Source, don't execute.
# Mirrors the smart-lora jet_fingerprinting setup.

export HF_HOME=${HF_HOME:-/network/scratch/i/istabrak.abbes/.cache/huggingface}   # override on other clusters
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
# Force cache use: all models/datasets are cached, and gated repos (Llama) 401
# in online mode. Override with HF_HUB_OFFLINE=0 only if you need a fresh download.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Python interpreter (reuse the cluster env that already has torch/transformers/peft)
# NOTE: the old jet_fingerprinting env lived on /network/scratch and was deleted
# by the scratch auto-purge (files unused ~90d). Rebuilt in $HOME (purge-proof).
export RF_PYTHON=${RF_PYTHON:-/home/mila/i/istabrak.abbes/envs/rethink/bin/python}

# Repo root
export RF_ROOT=${RF_ROOT:-/network/scratch/i/istabrak.abbes/rethink_forgetting}
