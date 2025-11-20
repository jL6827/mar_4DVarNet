#!/usr/bin/env python3
"""
Evaluation script:
- Loads outputs/best_model.pt (or specified path)
- Rebuilds dataset and test split (same 85/15 split with seed)
- Runs model on test set and computes MAE per-day and per-variable (only at observed points)
- Saves CSVs into outputs/: eval_per_day.csv, eval_per_var.csv, checkpoints.csv
Usage:
  python eval.py --model_path outputs/best_model.pt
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
import csv

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="processed_data_mean.csv")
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

    dataset = OceanDailyDataset(args.data_csv, nx=cfg["nx"], ny=cfg["ny"], nz=cfg["nz"])
    train_dates, test_dates = make_split(dataset.dates, train_frac=0.85, seed=args.seed)
    test_ds = dataset.subset_by_dates(test_dates)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    in_ch = dataset.n_vars * 2
    out_ch = dataset.n_vars
    model = UnrolledRecon(in_ch=in_ch, out_ch=out_ch, K=6, base_channels=cfg.get("base_channels", 16))
    # load weights
    if not os.path.isfile(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    state_dict = torch.load(args.model_path, map_location=device)
    # If it's a state_dict saved via torch.save(model.state_dict()), load directly; otherwise try to extract 'model_state'
    try:
        # state might be a plain state_dict or a wrapped dict
        if isinstance(state_dict, dict) and any(k.startswith("module.") or k in state_dict for k in state_dict.keys()):
            model.load_state_dict(state_dict)
        else:
            # attempt to treat as saved dict with 'model_state'
            model.load_state_dict(state_dict.get("model_state", state_dict))
    except Exception:
        # fallback: attempt direct load
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    per_day_records = []
    # accumulate per-variable global sums and counts
    var_sums = np.zeros(out_ch, dtype=float)
    var_counts = np.zeros(out_ch, dtype=int)

    with torch.no_grad():
        for idx in range(len(test_ds)):
            sample = test_ds[idx]
            date = sample["date"]
            obs_grid = torch.from_numpy(sample["obs_grid"]).unsqueeze(0).to(device)   # [1,C,Z,Y,X]
            obs_mask = torch.from_numpy(sample["obs_mask"]).unsqueeze(0).to(device)
            init_grid = torch.from_numpy(sample["init_grid"]).unsqueeze(0).to(device)
            pred = model(init_grid, obs_grid, obs_mask)  # [1,C,Z,Y,X]
            abs_err = torch.abs(pred - obs_grid).cpu().numpy()[0]   # [C,Z,Y,X]
            mask = obs_mask.cpu().numpy()[0]                       # [C,Z,Y,X]

            per_var_mae = []
            overall_sum = 0.0
            overall_count = 0
            row = {"date": str(date)}
            for vi, varname in enumerate(cfg.get("vars", ["so","thetao","uo","vo"])):
                m = mask[vi]
                if m.sum() > 0:
                    mae_vi = (abs_err[vi] * m).sum() / m.sum()
                    row[f"mae_{varname}"] = float(mae_vi)
                    per_var_mae.append(mae_vi)
                    var_sums[vi] += (abs_err[vi] * m).sum()
                    var_counts[vi] += int(m.sum())
                    overall_sum += (abs_err[vi] * m).sum()
                    overall_count += int(m.sum())
                else:
                    row[f"mae_{varname}"] = float("nan")
                    per_var_mae.append(np.nan)
            row["mae_overall"] = float(overall_sum / overall_count) if overall_count > 0 else float("nan")
            per_day_records.append(row)

    # save per-day CSV
    per_day_df = pd.DataFrame(per_day_records)
    per_day_csv = os.path.join(args.out_dir, "eval_per_day.csv")
    per_day_df.to_csv(per_day_csv, index=False)
    print(f"Saved per-day MAE to {per_day_csv}")

    # compute per-variable aggregated MAE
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

    # Parse outputs/*.pt checkpoint metadata (epoch if available)
    ckpts = glob(os.path.join(args.out_dir, "*.pt"))
    ckpt_rows = []
    for p in ckpts:
        info = {"path": p}
        try:
            data = torch.load(p, map_location="cpu")
            if isinstance(data, dict) and "epoch" in data:
                info["epoch"] = int(data["epoch"])
            else:
                info["epoch"] = ""
        except Exception as e:
            info["epoch"] = ""
        ckpt_rows.append(info)
    ckpt_csv = os.path.join(args.out_dir, "checkpoints.csv")
    pd.DataFrame(ckpt_rows).to_csv(ckpt_csv, index=False)
    print(f"Saved checkpoint list to {ckpt_csv}")

    print("Evaluation complete.")

if __name__ == "__main__":
    main()