"""
OceanDailyDataset (robust date parsing)

- Reads a CSV of sparse observations and maps each day's observations to a regular grid.
- Robustly finds the time/date column by:
    * normalizing column names (strip, lower)
    * trying common candidates: 'time','date','datetime','timestamp'
    * if none found, uses the first column
- If parsing fails, raises informative error and prints df.head() and columns for debugging.

Expected variable columns (default): ['so','thetao','uo','vo']
"""
import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict
import math
from torch.utils.data import Dataset

VAR_NAMES = ["so", "thetao", "uo", "vo"]

def _find_date_column(df: pd.DataFrame):
    # normalize column names for matching
    cols_orig = list(df.columns)
    cols_norm = [c.strip().lower() for c in cols_orig]
    # candidate names
    candidates = ["time", "date", "datetime", "timestamp"]
    for cand in candidates:
        if cand in cols_norm:
            idx = cols_norm.index(cand)
            return cols_orig[idx]
    # try containing 'time' or 'date' fragment
    for i, c in enumerate(cols_norm):
        if "time" in c or "date" in c:
            return cols_orig[i]
    # fallback: first column
    return cols_orig[0]

class OceanDailyDataset:
    def __init__(self, csv_path, nx=None, ny=None, nz=None, var_names=VAR_NAMES, date_col=None):
        """
        csv_path: path to CSV file
        nx,ny,nz: grid resolution (if None defaults used)
        var_names: list of variable column names expected in CSV
        date_col: optional explicit column name for date/time (if provided, it'll be used)
        """
        self.csv_path = csv_path
        self.var_names = var_names
        # read CSV (let pandas infer dtypes). Do not set index_col.
        try:
            self.df = pd.read_csv(csv_path)
        except Exception as e:
            raise ValueError(f"Failed to read CSV '{csv_path}': {e}")

        # sanitize column names: strip whitespace (we'll preserve originals for indexing)
        self.df.columns = [c.strip() for c in self.df.columns.astype(str)]

        # determine date column
        if date_col:
            if date_col not in self.df.columns:
                raise ValueError(f"Provided date_col '{date_col}' not found in CSV columns: {list(self.df.columns)}")
            date_column = date_col
        else:
            date_column = _find_date_column(self.df)

        # parse dates robustly
        try:
            # allow flexible parsing; if fails, raise to produce helpful message
            self.df["date"] = pd.to_datetime(self.df[date_column], errors="raise").dt.date
        except Exception as e:
            # provide diagnostic info for easier debugging
            sample_head = self.df.head(5).to_string()
            cols = list(self.df.columns)
            raise ValueError(
                f"Failed to parse dates from column '{date_column}' in CSV '{csv_path}'.\n"
                f"Underlying error: {e}\n\n"
                f"CSV columns: {cols}\n\n"
                f"Sample of first 5 rows:\n{sample_head}\n\n"
                f"Please ensure the CSV has a date/time column in a standard format (e.g. '2023-03-01' or '2023/3/1' or ISO '2023-03-01 00:00:00')."
            )

        self.dates = sorted(self.df["date"].unique())
        if len(self.dates) == 0:
            raise ValueError("No valid dates found after parsing the date column.")

        # bounds (ensure the required coordinate columns exist)
        required_coords = ["longitude", "latitude", "depth"]
        for rc in required_coords:
            if rc not in self.df.columns:
                raise ValueError(f"Required column '{rc}' not found in CSV '{csv_path}'. Found columns: {list(self.df.columns)}")

        self.min_lon, self.max_lon = self.df["longitude"].min(), self.df["longitude"].max()
        self.min_lat, self.max_lat = self.df["latitude"].min(), self.df["latitude"].max()
        self.min_depth, self.max_depth = self.df["depth"].min(), self.df["depth"].max()

        # choose grid sizes if None (moderate defaults)
        if nx is None:
            self.nx = 48
        else:
            self.nx = nx
        if ny is None:
            self.ny = 48
        else:
            self.ny = ny
        if nz is None:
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
            counts = np.zeros_like(grid, dtype=np.int32)
            for _, row in day_df.iterrows():
                lon = row["longitude"]
                lat = row["latitude"]
                depth = row["depth"]
                ix, iy, iz = self._bin_index(lon, lat, depth)
                for vi, var in enumerate(self.var_names):
                    if var not in row or pd.isna(row[var]):
                        continue
                    try:
                        v = float(row[var])
                    except Exception:
                        continue
                    grid[vi, iz, iy, ix] += v
                    counts[vi, iz, iy, ix] += 1
                    mask[vi, iz, iy, ix] = 1.0
            nz_idx = counts > 0
            grid[nz_idx] = grid[nz_idx] / counts[nz_idx]
            self.obs_grids.append(grid)
            self.obs_masks.append(mask)
        self.obs_grids = np.array(self.obs_grids)   # [ndays, C, nz, ny, nx]
        self.obs_masks = np.array(self.obs_masks)

    def __len__(self):
        return len(self.dates)

    def __getitem__(self, idx):
        obs_grid = self.obs_grids[idx]
        obs_mask = (self.obs_masks[idx] > 0).astype(np.float32)
        init_grid = np.zeros_like(obs_grid, dtype=np.float32)
        return {
            "date": self.dates[idx],
            "obs_grid": obs_grid,
            "obs_mask": obs_mask,
            "init_grid": init_grid
        }

    def subset_by_dates(self, dates_subset):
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
    import torch
    obs_grid = np.stack([b["obs_grid"] for b in batch], axis=0)
    obs_mask = np.stack([b["obs_mask"] for b in batch], axis=0)
    init_grid = np.stack([b["init_grid"] for b in batch], axis=0)
    sample = {
        "obs_grid": torch.from_numpy(obs_grid),
        "obs_mask": torch.from_numpy(obs_mask),
        "init_grid": torch.from_numpy(init_grid)
    }
    return sample