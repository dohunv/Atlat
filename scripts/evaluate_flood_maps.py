"""So sánh bản đồ độ sâu cực đại từ các GeoTIFF cực đại ngày, đơn vị mét."""
import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def event_peak(folder, days, grid):
    peak = None
    valid = None
    for day in days:
        path = folder / f"{day}.tif"
        with rasterio.open(path) as src:
            signature = (src.crs, src.transform, src.shape)
            if src.count != 1 or src.crs is None or (grid is not None and signature != grid):
                raise ValueError(f"Sai lưới, CRS hoặc số băng tại {path}")
            grid = signature
            a = src.read(1, masked=True).astype("float64").filled(np.nan)
        known = np.isfinite(a)
        if (a[known] < 0).any():
            raise ValueError(f"Độ sâu âm ngoài vùng NoData tại {path}")
        if peak is None:
            peak, valid = a, known
        else:
            valid &= known
            peak = np.fmax(peak, a)
    peak[~valid] = np.nan
    return peak, grid


def evaluate(reference_folder, tft_folder, gnn_folder, start, end, output):
    if end < start:
        raise ValueError("Ngày kết thúc phải từ ngày bắt đầu trở đi.")
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    reference, grid = event_peak(reference_folder, days, None)
    predictions = {name: event_peak(folder, days, grid)[0]
                   for name, folder in [("TFT", tft_folder), ("GNN–TFT", gnn_folder)]}
    valid = np.isfinite(reference)
    for pred in predictions.values():
        valid &= np.isfinite(pred)
    if not valid.any():
        raise ValueError("Không có ô hợp lệ chung trong toàn bộ kỳ.")
    reference[~valid] = np.nan
    for pred in predictions.values():
        pred[~valid] = np.nan
    errors = {name: np.abs(pred-reference) for name, pred in predictions.items()}
    depth_scale = max(.05, np.nanmax(reference), *(np.nanmax(p) for p in predictions.values()))
    error_scale = max(.01, *(np.nanmax(e) for e in errors.values()))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    rows = []
    for axis, (name, pred) in zip(axes, predictions.items()):
        err = errors[name]
        for ax, values, title, cmap, vmax in zip(axis, [reference, pred, err],
                ["Tham chiếu", name, "Sai số tuyệt đối"], ["Blues", "Blues", "magma"],
                [depth_scale, depth_scale, error_scale]):
            image = ax.imshow(values, vmin=0, vmax=vmax, cmap=cmap, interpolation="nearest")
            ax.set_title(title)
            ax.set_axis_off()
            fig.colorbar(image, ax=ax, shrink=.75, label="m")
        for threshold in [.05, .30]:
            wet = reference[valid] > threshold
            predicted_wet = pred[valid] > threshold
            union = np.count_nonzero(wet | predicted_wet)
            rows.append(dict(model=name, start=start, end=end, valid_cells=int(valid.sum()),
                             mae_m=float(np.nanmean(err)), rmse_m=float(np.sqrt(np.nanmean(err**2))),
                             threshold_m=threshold, csi=float((wet & predicted_wet).sum()/union) if union else None))
    fig.suptitle(f"Độ sâu ngập cực đại từ {start} đến {end}")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/"event_max_depth.png", dpi=150)
    plt.close(fig)
    with (output/"metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["reference", "tft", "gnn-tft", "output"]:
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025,10,23))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025,10,27))
    args = parser.parse_args()
    evaluate(args.reference, args.tft, args.gnn_tft, args.start, args.end, args.output)

