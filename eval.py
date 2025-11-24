#!/usr/bin/env python3
"""
Evaluation script that supports:
- using an independent test CSV (--test_csv)
- or (legacy) using a single CSV and doing the same 85/15 split as training if --test_csv not provided.

Produces:
- outputs/eval_per_day.csv
- outputs/eval_per_var.csv
"""
import os
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from dataset import OceanDailyDataset
from model import UnrolledRecon
from utils import make_split, load_config, ensure_dir
from glob import glob

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default=None, help="legacy single CSV")
    parser.add_argument("--test_csv", type=str, default=None, help="independent test CSV")
    parser.add_argument("--model_path", type=str, default="outputs/best_model.pt")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--nx", type=int, default=None)
    parser.add_argument("--ny", type=int, default=None)
    parser.add_argument("--nz", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()

def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    cfg = load_config()
    if args.nx: cfg["nx"] = args.nx
    if args.ny: cfg["ny"] = args.ny
    if args.nz: cfg["nz"] = args.nz

    # Decide test dataset mode
    if args.test_csv:
        print(f"Using provided test CSV: {args.test_csv}")
        test_dataset = OceanDailyDataset(args.test_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
    else:
        data_csv = args.data_csv if args.data_csv else "processed_data_mean.csv"
        print(f"No test CSV given; using single CSV and splitting 85/15: {data_csv}")
        full_dataset = OceanDailyDataset(data_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
        _, test_dates = make_split(full_dataset.dates, train_frac=0.85, seed=args.seed)
        test_dataset = full_dataset.subset_by_dates(test_dates)

    device = torch.device(args.device)
    n_vars = test_dataset.parent.n_vars if hasattr(test_dataset, "parent") else test_dataset.n_vars
    in_ch = n_vars * 2
    out_ch = n_vars
    model = UnrolledRecon(in_ch=in_ch, out_ch=out_ch, K=6, base_channels=cfg.get("base_channels", 16))
    if not os.path.isfile(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    state = torch.load(args.model_path, map_location=device)
    try:
        model.load_state_dict(state)
    except Exception:
        model.load_state_dict(state.get("model_state", state))
    model.to(device)
    model.eval()

    per_day_records = []
    var_sums = np.zeros(out_ch, dtype=float)
    var_counts = np.zeros(out_ch, dtype=int)

    with torch.no_grad():
        for idx in range(len(test_dataset)):
            sample = test_dataset[idx]
            date = sample["date"]
            obs_grid = torch.from_numpy(sample["obs_grid"]).unsqueeze(0).to(device)
            obs_mask = torch.from_numpy(sample["obs_mask"]).unsqueeze(0).to(device)
            init_grid = torch.from_numpy(sample["init_grid"]).unsqueeze(0).to(device)
            pred = model(init_grid, obs_grid, obs_mask)
            abs_err = torch.abs(pred - obs_grid).cpu().numpy()[0]
            mask = obs_mask.cpu().numpy()[0]
            row = {"date": str(date)}
            overall_sum = 0.0
            overall_count = 0
            for vi, varname in enumerate(cfg.get("vars", ["so","thetao","uo","vo"])):
                m = mask[vi]
                if m.sum() > 0:
                    mae_vi = (abs_err[vi] * m).sum() / m.sum()
                    row[f"mae_{varname}"] = float(mae_vi)
                    var_sums[vi] += (abs_err[vi] * m).sum()
                    var_counts[vi] += int(m.sum())
                    overall_sum += (abs_err[vi] * m).sum()
                    overall_count += int(m.sum())
                else:
                    row[f"mae_{varname}"] = float("nan")
            row["mae_overall"] = float(overall_sum / overall_count) if overall_count > 0 else float("nan")
            per_day_records.append(row)

    per_day_df = pd.DataFrame(per_day_records)
    per_day_csv = os.path.join(args.out_dir, "eval_per_day.csv")
    per_day_df.to_csv(per_day_csv, index=False)
    print(f"Saved per-day MAE to {per_day_csv}")

    per_var_list = []
    for vi, varname in enumerate(cfg.get("vars", ["so","thetao","uo","vo"])):
        if var_counts[vi] > 0:
            agg_mae = var_sums[vi] / var_counts[vi]
        else:
            agg_mae = float("nan")
        per_var_list.append({"variable": varname, "mae": float(agg_mae), "count": int(var_counts[vi])})
    per_var_df = pd.DataFrame(per_var_list)
    per_var_csv = os.path.join(args.out_dir, "eval_per_var.csv")
    per_var_df.to_csv(per_var_csv, index=False)
    print(f"Saved per-variable aggregated MAE to {per_var_csv}")

    # write simple checkpoint list
    ckpts = glob(os.path.join(args.out_dir, "*.pt"))
    ckpt_rows = []
    for p in ckpts:
        info = {"path": p}
        try:
            data = torch.load(p, map_location="cpu")
            info["epoch"] = int(data.get("epoch", "")) if isinstance(data, dict) else ""
        except Exception:
            info["epoch"] = ""
        ckpt_rows.append(info)
    ckpt_csv = os.path.join(args.out_dir, "checkpoints.csv")
    pd.DataFrame(ckpt_rows).to_csv(ckpt_csv, index=False)
    print(f"Saved checkpoint list to {ckpt_csv}")

    print("Evaluation complete.")

if __name__ == "__main__":
    main()