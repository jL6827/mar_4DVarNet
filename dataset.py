"""
OceanDailyDataset
- Reads processed_data_mean.csv
- Builds a regular grid over (lon,lat,depth) using nx,ny,nz (if None, picks reasonable defaults)
- For each unique day creates:
    - obs_grid: [C, nz, ny, nx] with observed values placed at nearest grid cell (averaging if multiple fall into same cell)
    - obs_mask: same shape with 1 at observed positions, else 0
    - init_grid: initial grid for model input (here zeros by default)
- variables order: ['so','thetao','uo','vo'] (can be modified)
"""
import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict
import math
from torch.utils.data import Dataset

VAR_NAMES = ["so", "thetao", "uo", "vo"]

class OceanDailyDataset:
    def __init__(self, csv_path, nx=None, ny=None, nz=None, var_names=VAR_NAMES):
        self.csv_path = csv_path
        self.var_names = var_names
        self.df = pd.read_csv(csv_path)
        # parse time robustly using pandas (handles "2023-03-01", "2023/3/1", etc.)
        try:
            self.df["date"] = pd.to_datetime(self.df["time"], infer_datetime_format=True, errors="raise").dt.date
        except Exception as e:
            raise ValueError(f"Failed to parse dates in column 'time'. Please ensure values like '2023-03-01' or '2023/3/1'. Underlying error: {e}")

        self.dates = sorted(self.df["date"].unique())
        if len(self.dates) == 0:
            raise ValueError("No valid dates found after parsing 'time' column.")

        # bounds
        self.min_lon, self.max_lon = self.df["longitude"].min(), self.df["longitude"].max()
        self.min_lat, self.max_lat = self.df["latitude"].min(), self.df["latitude"].max()
        self.min_depth, self.max_depth = self.df["depth"].min(), self.df["depth"].max()
        # choose grid sizes if None (moderate defaults for example data)
        if nx is None:
            self.nx = 64
        else:
            self.nx = nx
        if ny is None:
            self.ny = 64
        else:
            self.ny = ny
        if nz is None:
            # pick nz based on unique depth count capped
            uniq_depths = np.unique(self.df["depth"].round(2))
            self.nz = min(8, max(4, len(uniq_depths)//3))
        else:
            self.nz = nz
        # create bin edges
        self.lon_edges = np.linspace(self.min_lon, self.max_lon, self.nx+1)
        self.lat_edges = np.linspace(self.min_lat, self.max_lat, self.ny+1)
        self.depth_edges = np.linspace(self.min_depth, self.max_depth, self.nz+1)
        self.n_vars = len(self.var_names)

        # Precompute per-day grids
        self.day_index = {d:i for i,d in enumerate(self.dates)}
        self._build_day_grids()

    def _bin_index(self, lon, lat, depth):
        ix = np.searchsorted(self.lon_edges, lon, side="right") - 1
        iy = np.searchsorted(self.lat_edges, lat, side="right") - 1
        iz = np.searchsorted(self.depth_edges, depth, side="right") - 1
        # clamp
        ix = max(0, min(self.nx-1, ix))
        iy = max(0, min(self.ny-1, iy))
        iz = max(0, min(self.nz-1, iz))
        return ix, iy, iz

    def _build_empty_grid(self):
        return np.zeros((self.n_vars, self.nz, self.ny, self.nx), dtype=np.float32)

    def _build_day_grids(self):
        # initialize containers
        self.obs_grids = []
        self.obs_masks = []
        for d in self.dates:
            day_df = self.df[self.df["date"] == d]
            grid = self._build_empty_grid()
            mask = np.zeros_like(grid, dtype=np.float32)
            # use counters for averaging if multiple obs fall into same cell
            counts = np.zeros_like(grid, dtype=np.int32)
            for _, row in day_df.iterrows():
                lon = row["longitude"]
                lat = row["latitude"]
                depth = row["depth"]
                ix, iy, iz = self._bin_index(lon, lat, depth)
                for vi, var in enumerate(self.var_names):
                    # guard against missing columns/NaN
                    try:
                        v = float(row[var])
                    except Exception:
                        # skip missing or non-numeric entries
                        continue
                    grid[vi, iz, iy, ix] += v
                    counts[vi, iz, iy, ix] += 1
                    mask[vi, iz, iy, ix] = 1.0
            # average where counts>0
            nz_idx = counts > 0
            grid[nz_idx] = grid[nz_idx] / counts[nz_idx]
            self.obs_grids.append(grid)
            self.obs_masks.append(mask)
        # convert to numpy arrays for fast indexing
        self.obs_grids = np.array(self.obs_grids)   # [ndays, C, nz, ny, nx]
        self.obs_masks = np.array(self.obs_masks)

    def __len__(self):
        return len(self.dates)

    def __getitem__(self, idx):
        # returns dict for the day idx
        obs_grid = self.obs_grids[idx]        # observed values at observed locations (0 elsewhere)
        obs_mask = (self.obs_masks[idx] > 0).astype(np.float32)
        # initial grid: zeros by default (can be changed to interpolated init)
        init_grid = np.zeros_like(obs_grid, dtype=np.float32)
        return {
            "date": self.dates[idx],
            "obs_grid": obs_grid,
            "obs_mask": obs_mask,
            "init_grid": init_grid
        }

    def subset_by_dates(self, dates_subset):
        # return a lightweight wrapper dataset over the selected date list
        inds = [self.day_index[d] for d in dates_subset]
        sub = OceanDailySubset(self, inds)
        return sub

class OceanDailySubset(Dataset):
    def __init__(self, parent: OceanDailyDataset, inds):
        self.parent = parent
        self.inds = inds

    def __len__(self):
        return len(self.inds)

    def __getitem__(self, idx):
        return self.parent[self.inds[idx]]

def collate_fn(batch):
    # batch is list of dicts
    B = len(batch)
    obs_grid = np.stack([b["obs_grid"] for b in batch], axis=0)   # [B,C,nz,ny,nx]
    obs_mask = np.stack([b["obs_mask"] for b in batch], axis=0)
    init_grid = np.stack([b["init_grid"] for b in batch], axis=0)
    # For model input we concatenate obs_grid and mask as channels (so in_ch = C*2)
    # but keep obs_grid and obs_mask as separate outputs for loss.
    sample = {
        "obs_grid": torch_from_numpy(obs_grid),
        "obs_mask": torch_from_numpy(obs_mask),
        "init_grid": torch_from_numpy(init_grid)
    }
    return sample

def torch_from_numpy(a: np.ndarray):
    import torch
    return torch.from_numpy(a)