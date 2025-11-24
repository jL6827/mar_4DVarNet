#!/usr/bin/env python3
"""
Train / evaluate template for sparse ocean observations -> full-grid reconstruction

Supports two modes:
1) Separate train/test CSVs provided via --train_csv and --test_csv: use them directly.
2) Single CSV provided via --data_csv: perform 85%/15% random split by date (legacy behavior).

Examples:
  # using separate CSVs
  python train.py --train_csv processed_data_mean_train.csv --test_csv processed_data_mean_test.csv --epochs 50

  # using single CSV (legacy)
  python train.py --data_csv processed_data_mean.csv --epochs 50
"""
import os
import argparse
import random
import numpy as np
import torch
torch.backends.cudnn.benchmark = True
from torch.utils.data import DataLoader
from dataset import OceanDailyDataset, collate_fn
from model import UnrolledRecon
from utils import make_split, save_checkpoint, load_config, ensure_dir
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default=None,
                        help="(legacy) single CSV containing all dates; will be split 85/15 by date if --train_csv/--test_csv not provided")
    parser.add_argument("--train_csv", type=str, default=None, help="optional: CSV for training days")
    parser.add_argument("--test_csv", type=str, default=None, help="optional: CSV for testing days")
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
        x0 = batch["init_grid"].to(device)
        obs_grid = batch["obs_grid"].to(device)
        obs_mask = batch["obs_mask"].to(device)
        optim.zero_grad()
        pred = model(x0, obs_grid, obs_mask)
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

    cfg = load_config()
    if args.nx: cfg["nx"] = args.nx
    if args.ny: cfg["ny"] = args.ny
    if args.nz: cfg["nz"] = args.nz
    if args.base_channels: cfg["base_channels"] = args.base_channels

    # Decide dataset mode
    if args.train_csv and args.test_csv:
        # Mode A: use provided train/test CSVs
        print(f"Using separate train/test CSVs:\n  train: {args.train_csv}\n  test:  {args.test_csv}")
        train_dataset = OceanDailyDataset(args.train_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
        test_dataset = OceanDailyDataset(args.test_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
    else:
        # Mode B: single CSV expected (legacy)
        data_csv = args.data_csv if args.data_csv else "processed_data_mean.csv"
        print(f"Using single CSV and splitting by date (85/15): {data_csv}")
        full_dataset = OceanDailyDataset(data_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
        train_dates, test_dates = make_split(full_dataset.dates, train_frac=0.85, seed=args.seed)
        train_dataset = full_dataset.subset_by_dates(train_dates)
        test_dataset = full_dataset.subset_by_dates(test_dates)

    print(f"Train days: {len(train_dataset)}, Test days: {len(test_dataset)}")
    print(f"Grid shape (nx,ny,nz): ({cfg['nx']}, {cfg['ny']}, {cfg['nz']}); channels: {train_dataset.parent.n_vars if hasattr(train_dataset, 'parent') else train_dataset.n_vars}")
    print(f"Model base_channels: {cfg.get('base_channels', 16)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device(args.device)
    # dataset might be subset wrapper; get n_vars robustly
    n_vars = train_dataset.parent.n_vars if hasattr(train_dataset, "parent") else train_dataset.n_vars
    in_ch = n_vars * 2
    out_ch = n_vars
    model = UnrolledRecon(in_ch=in_ch, out_ch=out_ch, K=args.K,
                         base_channels=cfg.get("base_channels", 16)).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_mae = 1e9
    for epoch in range(1, args.epochs+1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, optim, device)
        test_mae = eval_epoch(model, test_loader, device)
        print(f"Epoch {epoch} - train_loss(MAE@obs)={train_loss:.6f}  test_MAE@obs={test_mae:.6f}")
        ckpt_path = os.path.join(args.out_dir, f"ckpt_epoch{epoch}.pt")
        save_checkpoint({"epoch": epoch, "model_state": model.state_dict(), "optim_state": optim.state_dict()}, ckpt_path)
        if test_mae < best_mae:
            best_mae = test_mae
            best_path = os.path.join(args.out_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
    print("Training finished. Best test MAE:", best_mae)

if __name__ == "__main__":
    main()