# Sparse-observed -> grid reconstruction template (PyTorch)

This repository contains a runnable template to train a simple unrolled-style reconstruction network
for irregular sparse ocean observations mapped to a regular (lon,lat,depth) grid.

Key points:
- Input CSV must be named `processed_data_mean.csv` and placed in the same directory as `train.py`.
- The CSV should have columns: time, segment_id, latitude, longitude, depth, so, thetao, uo, vo
  (this matches the example you provided).
- The pipeline:
  1. Map daily observations to a regular 3D grid (lon x lat x depth).
  2. For each day, create `obs_grid` (values at observed cells, zeros elsewhere) and `obs_mask`.
  3. Train an unrolled reconstruction: repeated (data-consistency: hard replace obs -> denoiser).
  4. Evaluate MAE on test days (computed at observed locations only).

Files provided:
- `train.py` : main training/eval script. Default settings workable for the example CSV.
- `dataset.py` : dataset and preprocessing (maps observations to grid).
- `model.py` : unrolled recon model (data-consistency + small 3D UNet).
- `utils.py` : small helpers.
- `requirements.txt` : pip requirements.

Quick start
1. Create a virtualenv and install dependencies:
   pip install -r requirements.txt

2. Put your file `processed_data_mean.csv` next to the scripts.

3. Run training (example):
   python train.py --epochs 50 --batch_size 4

   The script will:
   - auto-build a grid (default nx=64, ny=64, nz=8) based on your data ranges,
   - split days into train/test with a 85%/15% split,
   - train and report MAE on the test set (computed at observed locations),
   - save checkpoints into `outputs/`.

Notes and suggestions
- Grid sizing: defaults are moderate for the sample file. For larger areas or denser data, decrease nx/ny or increase depending on your GPU memory. You can pass `--nx`, `--ny`, `--nz` to `train.py`.
- Initialization: this template uses zero initialization; later you can provide your PDE model outputs as init by modifying dataset init_grid.
- Loss & metrics: as requested, we use MAE at observed points. You can add extra regularizers (temporal smoothness, gradient penalties) easily.
- Temporal modeling: this template treats each day independently. If you later want a 4D (time-aware) model, replace the UNet with a spatio-temporal network or use sliding time windows and treat time as a dimension.
- Evaluation: the script prints test MAE per epoch. For more extensive analysis, add deeper logging or plotting (examples in `matplotlib`).

If you want,下一步我可以：
- 把数据预处理（mapping）部分做得更精细（例如用加权平均或 IDW 插值代替 nearest-bin），
- 把训练示例改为带有小的 validation 折（用于 early stopping）并输出 per-variable MAE （so/thetao/uo/vo）,
- 或者把模型改成时序窗口（4D）版以利用时间相关性。

现在你可以把 processed_data_mean.csv 放在同目录并运行 `python train.py`。如果你想我马上为你把某些参数（例如 nx/ny/nz）调整为更合适的值，请告诉我你的机器 GPU 内存（例如 8GB / 16GB），或者我可以基于你给的 CSV 给出更具体的网格建议（我已在代码中做了合理默认）。