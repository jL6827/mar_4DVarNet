#!/usr/bin/env python3
"""
Train / evaluate template for sparse ocean observations -> full-grid reconstruction
Uses processed_data_mean.csv as input (file name fixed as requested).
"""
import os
import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import OceanDailyDataset, collate_fn
from model import UnrolledRecon
from utils import make_split, save_checkpoint, load_config, ensure_dir
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="processed_data_mean.csv")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--nx", type=int, default=None, help="grid x size (lon). If None use config default")
    parser.add_argument("--ny", type=int, default=None, help="grid y size (lat). If None use config default")
    parser.add_argument("--nz", type=int, default=None, help="depth levels. If None use config default")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--K", type=int, default=6, help="number of unrolled iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base_channels", type=int, default=None, help="override base channels for UNet (if None use config default)")
    return parser.parse_args()

def train_epoch(model, loader, optim, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in tqdm(loader, desc="train batches"):
        x0 = batch["init_grid"].to(device)               # [B, C, nz, ny, nx]
        obs_grid = batch["obs_grid"].to(device)
        obs_mask = batch["obs_mask"].to(device)          # 1 at observed entries
        optim.zero_grad()
        pred = model(x0, obs_grid, obs_mask)             # predict full grid
        # compute MAE at observed points only
        loss = torch.abs(pred - obs_grid)
        loss = (loss * obs_mask).sum() / (obs_mask.sum() + 1e-8)
        loss.backward()
        optim.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(1, n_batches)

def eval_epoch(model, loader, device):
    model.eval()
    total_mae = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            x0 = batch["init_grid"].to(device)
            obs_grid = batch["obs_grid"].to(device)
            obs_mask = batch["obs_mask"].to(device)
            pred = model(x0, obs_grid, obs_mask)
            mae = torch.abs(pred - obs_grid)
            mae = (mae * obs_mask).sum() / (obs_mask.sum() + 1e-8)
            total_mae += mae.item()
            n_batches += 1
    return total_mae / max(1, n_batches)

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ensure_dir(args.out_dir)

    # Load config / dataset
    config = load_config()  # default config values
    # override grid sizes if provided
    if args.nx: config["nx"] = args.nx
    if args.ny: config["ny"] = args.ny
    if args.nz: config["nz"] = args.nz
    if args.base_channels: config["base_channels"] = args.base_channels

    # create dataset: dataset will auto choose grid based on CSV extents if nx/ny/nz None
    dataset = OceanDailyDataset(args.data_csv, nx=config["nx"], ny=config["ny"], nz=config["nz"])
    # dataset exposes .dates list; do 85/15 split by unique dates
    train_dates, test_dates = make_split(dataset.dates, train_frac=0.85, seed=args.seed)
    train_ds = dataset.subset_by_dates(train_dates)
    test_ds = dataset.subset_by_dates(test_dates)

    print(f"Total days: {len(dataset.dates)}, train days: {len(train_dates)}, test days: {len(test_dates)}")
    print(f"Grid shape (nx,ny,nz): {dataset.nx,dataset.ny,dataset.nz}; channels: {dataset.n_vars}")
    print(f"Model base_channels: {config.get('base_channels', 16)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device(args.device)
    in_ch = dataset.n_vars * 2
    out_ch = dataset.n_vars
    model = UnrolledRecon(in_ch=in_ch, out_ch=out_ch, K=args.K,
                         base_channels=config.get("base_channels", 16)).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_mae = 1e9
    for epoch in range(1, args.epochs+1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, optim, device)
        test_mae = eval_epoch(model, test_loader, device)
        print(f"Epoch {epoch} - train_loss(MAE@obs)={train_loss:.6f}  test_MAE@obs={test_mae:.6f}")
        # save checkpoint
        ckpt_path = os.path.join(args.out_dir, f"ckpt_epoch{epoch}.pt")
        save_checkpoint({"epoch": epoch, "model_state": model.state_dict(), "optim_state": optim.state_dict()}, ckpt_path)
        if test_mae < best_mae:
            best_mae = test_mae
            best_path = os.path.join(args.out_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
    print("Training finished. Best test MAE:", best_mae)

if __name__ == "__main__":
    main()