"""Train local flood models on a single snapshot or paired reservoir release histories."""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "exports/kaggle/vgtb-flood-200m/vgtb_flood_200m.npz"
OUTPUT = ROOT / "outputs/flood200m_local"
SPLITS = ("train", "validation", "test")


class FloodGNN(nn.Module):
    def __init__(self, n_features, hidden=48):
        super().__init__()
        self.hidden = nn.Linear(2 * n_features, hidden)
        self.head = nn.Linear(2 * hidden, 1)
        self.dropout = nn.Dropout(0.10)

    def forward(self, x, adjacency):
        x_near = torch.zeros_like(x) if adjacency is None else torch.sparse.mm(adjacency, x)
        h = self.dropout(torch.relu(self.hidden(torch.cat([x, x_near], dim=1))))
        h_near = torch.zeros_like(h) if adjacency is None else torch.sparse.mm(adjacency, h)
        return torch.sigmoid(self.head(torch.cat([h, h_near], dim=1))).squeeze(1)


def load_data(path):
    manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    target = "depth_m" if manifest.get("target_kind") == "snapshot_depth_m" else "flood_fraction"
    x, y, split, edges = (data[k] for k in ("x", target, "split", "edge_index"))
    features = data["feature_names"].tolist()
    if manifest["format_version"] != 1 or manifest["feature_names"] != features:
        raise ValueError("The data and manifest must describe the same version 1 feature set.")
    if x.shape != (manifest["labeled_cells"], len(features)) or y.shape != (len(x),):
        raise ValueError("Unexpected feature or target dimensions.")
    if split.shape != y.shape or not np.isin(split, [-1, 0, 1, 2]).all():
        raise ValueError("Invalid split codes.")
    if not np.isfinite(y).all() or (y < 0).any() or (target == "flood_fraction" and (y > 1).any()):
        raise ValueError("Invalid target values for the selected quantity.")
    if edges.ndim != 2 or edges.shape[0] != 2 or np.any((edges < 0) | (edges >= len(y))):
        raise ValueError("Unexpected edge indices.")
    src, dst = edges
    if (split[src] < 0).any() or not np.array_equal(split[src], split[dst]):
        raise ValueError("Edges must stay inside a single train, validation, or test partition.")
    subsets = {name: np.flatnonzero(split == code) for code, name in enumerate(SPLITS)}
    if any(len(indices) == 0 for indices in subsets.values()):
        raise ValueError("All three partitions must contain labeled cells.")
    return manifest, data, subsets, target


def normalize(raw, train):
    raw = np.where(np.isfinite(raw), raw, np.nan)
    fill = np.nanmedian(raw[train], axis=0)
    if not np.isfinite(fill).all():
        raise ValueError("At least one feature has no usable training values.")
    filled = np.where(np.isfinite(raw), raw, fill)
    mean = filled[train].mean(axis=0)
    std = filled[train].std(axis=0)
    scale = np.where(std > 1e-6, std, 1.0)
    return (filled - mean) / scale, {"fill": fill.tolist(), "mean": mean.tolist(), "scale": scale.tolist()}


def mean_adjacency(edges, n, device):
    a, b = edges
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    degree = np.bincount(dst, minlength=n)
    weights = (1 / degree[dst]).astype(np.float32)
    return torch.sparse_coo_tensor(
        np.vstack([dst, src]).astype(np.int64), weights, (n, n), device=device
    ).coalesce()


def train_model(x, y, adjacency, train, val, args, metric_scale):
    torch.manual_seed(args.seed)
    model = FloodGNN(x.shape[1]).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    history = []
    best_mae, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x, adjacency)
        loss = nn.functional.mse_loss(prediction[train], y[train])
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction = model(x, adjacency)
            train_mae = (prediction[train] - y[train]).abs().mean().item() * metric_scale
            val_mae = (prediction[val] - y[val]).abs().mean().item() * metric_scale
        history.append((epoch, train_mae, val_mae))
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    with torch.no_grad():
        prediction = model(x, adjacency).cpu().numpy()
    return model, prediction, history, best_epoch


def scores(observed, predicted, threshold, multiplier):
    residual = predicted - observed
    actual = observed >= threshold
    positive = predicted >= threshold
    tp = int(np.count_nonzero(actual & positive))
    fp = int(np.count_nonzero(~actual & positive))
    fn = int(np.count_nonzero(actual & ~positive))
    tn = len(observed) - tp - fp - fn
    csi_total = tp + fp + fn
    return {
        "mae": float(np.abs(residual).mean() * multiplier),
        "rmse": float(np.sqrt((residual ** 2).mean()) * multiplier),
        "bias": float(residual.mean() * multiplier),
        "predicted_mean": float(predicted.mean() * multiplier),
        "mae_dry": float(np.abs(residual[observed == 0]).mean() * multiplier) if (observed == 0).any() else None,
        "mae_wet": float(np.abs(residual[observed > 0]).mean() * multiplier) if (observed > 0).any() else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "csi": tp / csi_total if csi_total else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if csi_total else None,
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def render_comparison(output, xy, observed, predicted, depth):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    multiplier = 1 if depth else 100
    vmax = max(float(observed.max()), float(predicted.max()), 0.05) if depth else 100
    absolute_error = np.abs(predicted - observed)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.4), layout="constrained")
    for ax, values, title, color in zip(
        axes, [observed, predicted, absolute_error],
        ["Nhãn Copernicus", "Dự đoán GNN", "Sai số tuyệt đối"],
        ["Blues", "Blues", "Oranges"],
    ):
        plotted = ax.scatter(xy[:, 0] / 1000, xy[:, 1] / 1000, c=multiplier * values,
                             s=7, marker="s", linewidths=0, cmap=color, vmin=0, vmax=vmax)
        ax.set(title=title, xlabel="Tọa độ đông (km)", aspect="equal")
        if ax is axes[0]:
            ax.set_ylabel("Tọa độ bắc (km)")
        unit = ("Độ sâu (m)" if depth else
                "Điểm phần trăm" if ax is axes[-1] else "Diện tích ngập (%)")
        fig.colorbar(plotted, ax=ax, label=unit, shrink=0.78)
    title = "Độ sâu ngập tại giờ chụp" if depth else "Tỷ lệ ngập"
    fig.suptitle(f"{title} trên ô 200 m · vùng test · 05:36 ngày 28/10/2025")
    fig.savefig(output / ("depth_snapshot_comparison.png" if depth else "flood_fraction_comparison.png"), dpi=180)
    plt.close(fig)


def feature_coverage(raw, features, train, test):
    for values, name in zip(raw.T, features):
        tr = values[train]
        te = values[test]
        tr, te = tr[np.isfinite(tr)], te[np.isfinite(te)]
        if len(tr) == 0 or len(te) == 0:
            yield (name, len(tr), len(te), None, None, None, None, None)
            continue
        outside_pct = ((te < tr.min()) | (te > tr.max())).mean() * 100
        yield (name, len(tr), len(te), float(tr.min()), float(tr.max()), float(te.min()),
               float(te.max()), float(outside_pct))


def run(args):
    manifest, data, subsets, target = load_data(args.data)
    train, val, test = (subsets[name] for name in SPLITS)
    raw_x, y = data["x"], data[target]
    depth = target == "depth_m"
    if args.output is None:
        args.output = OUTPUT.with_name("flood200m_local_depth") if depth else OUTPUT
    unit = "m" if depth else "pp"
    multiplier = 1 if depth else 100
    target_scale = float(y[train].max()) if depth else 1.0
    if target_scale <= 0:
        raise ValueError("Training depths need a positive maximum.")
    thresholds = args.threshold or ([0.05, 0.30] if depth else [0.10])
    if not depth and any(threshold > 1 for threshold in thresholds):
        raise ValueError("Fraction thresholds must be at most 1, for example 0.10 for 10%.")
    features = data["feature_names"].tolist()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Device {device} | train {len(train):,} | validation {len(val):,} | test {len(test):,}", flush=True)
    x, normalization = normalize(raw_x, train)
    x_t, y_t = (torch.as_tensor(value, device=device) for value in (x, y / target_scale))
    train_t, val_t = (torch.as_tensor(value, device=device) for value in (train, val))
    adj = mean_adjacency(data["edge_index"], len(y), device)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = {
        "train_mean": np.full_like(y[test], y[train].mean()),
        "train_median": np.full_like(y[test], np.median(y[train])),
    }
    variants = [("gnn", x_t, adj)]
    if args.diagnose:
        variants.append(("gnn_no_neighbors", x_t, None))
        for name, prefix in [("gnn_no_rain", "imerg_"), ("gnn_no_sar", "sentinel1_")]:
            masked = x_t.clone()
            masked[:, [i for i, f in enumerate(features) if f.startswith(prefix)]] = 0
            variants.append((name, masked, adj))

    checkpoints = {}
    histories = []
    for name, inputs, graph in variants:
        model, fitted, history, best_epoch = train_model(
            inputs, y_t, graph, train_t, val_t, args, target_scale * multiplier
        )
        histories.extend((name, *row) for row in history)
        checkpoints[name] = {"best_epoch": best_epoch, "val_mae": history[best_epoch - 1][2]}
        predictions[name] = fitted[test] * target_scale
        print(f"{name} | epoch {best_epoch} | validation MAE {history[best_epoch - 1][2]:.3f} {unit}", flush=True)
        if name == "gnn":
            state = {key: value.cpu() for key, value in model.state_dict().items()}
            torch.save({"state_dict": state, "feature_names": features, "target": target,
                        "target_scale": target_scale, **normalization},
                       args.output / "flood_gnn.pt")

    observed = y[test]
    results = {str(threshold): {name: scores(observed, pred, threshold, multiplier)
                                for name, pred in predictions.items()} for threshold in thresholds}
    metrics = {
        "label_time": manifest["label_time"], "issue_time": manifest["issue_time"],
        "seed": args.seed, "max_epochs": args.epochs, "patience": args.patience,
        "device": str(device), "target": target, "units": unit, "target_scale": target_scale,
        "target_summary": {
            name: {"cells": len(ix), "positive_fraction": float((y[ix] > 0).mean()),
                   "mean_target": float(y[ix].mean())}
            for name, ix in subsets.items()
        },
        "validation_checkpoints": checkpoints, "test": results,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output / "training_history.csv",
              ["model", "epoch", f"train_mae_{unit}", f"validation_mae_{unit}"], histories)
    xy = data["xy_m"][test]
    write_csv(args.output / "test_predictions.csv",
              ["cell_id", "easting_m", "northing_m", f"observed_{target}", *predictions],
              zip(data["cell_id"][test], *xy.T, observed, *predictions.values()))
    keys = list(next(iter(results.values()))["gnn"])
    write_csv(args.output / "test_metrics.csv", ["model", "threshold", "error_unit", *keys],
              ((name, threshold, unit, *(value[k] for k in keys))
               for threshold, models in results.items() for name, value in models.items()))
    write_csv(args.output / "feature_coverage.csv",
              ["feature", "finite_train", "finite_test", "train_min", "train_max",
               "test_min", "test_max", "test_outside_train_minmax_pct"],
              feature_coverage(raw_x, features, train, test))
    render_comparison(args.output, xy, observed, predictions["gnn"], depth)
    print(f"Results: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--release-pairs", action="store_true", help="Train the two-output release-conditioned graph model.")
    parser.add_argument("--release-resolution", choices=("daily", "hourly"), default="daily")
    parser.add_argument("--scenario-csv", type=Path, help="Optional alternative 72-hour schedule for the 2025 context.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, action="append",
                        help="Repeat to report additional thresholds in native target units.")
    parser.add_argument("--diagnose", action="store_true", help="Compare fixed no-rain, no-SAR and no-neighbor runs.")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or any(not np.isfinite(t) or t <= 0 for t in args.threshold or []):
        parser.error("Use positive epochs, patience and thresholds.")
    if args.release_pairs:
        from flood_release_training import run_pairs
        run_pairs(args)
    else:
        if args.scenario_csv:
            parser.error("--scenario-csv requires --release-pairs")
        args.data = args.data or DATA
        run(args)
