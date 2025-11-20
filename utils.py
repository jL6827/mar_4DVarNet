"""
utility helpers: splitting dates list, saving checkpoints, simple config
"""
import json
import os
from typing import List
import random

def make_split(dates_list, train_frac=0.85, seed=42):
    random.seed(seed)
    dates = list(dates_list)
    random.shuffle(dates)
    n = len(dates)
    n_train = max(1, int(n * train_frac))
    train_dates = sorted(dates[:n_train])
    test_dates = sorted(dates[n_train:])
    return train_dates, test_dates

def save_checkpoint(state, path):
    import torch
    torch.save(state, path)

def load_config(path=None):
    # default config tuned for RTX 4060 Laptop (8GB)
    # Feel free to override by passing command-line args to train.py
    cfg = {
        # Grid defaults (moderate size for 8GB GPU)
        "nx": 48,
        "ny": 48,
        "nz": 6,
        # UNet channels base (reduced to fit 8GB)
        "base_channels": 16,
        "vars": ["so","thetao","uo","vo"],
    }
    return cfg

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)