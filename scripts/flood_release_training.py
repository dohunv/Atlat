"""Historical two-event experiment called by train_flood200m.py --release-pairs."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from train_flood200m import ROOT, mean_adjacency, normalize, scores


PAIRS = ROOT / "data/processed/flood_release_pairs/flood_release_pairs_200m.npz"


class ReleaseGraphModel(nn.Module):
    def __init__(self, n_spatial, n_release):
        super().__init__()
        self.local = nn.Linear(n_spatial, 48)
        self.release = nn.Linear(n_release, 48, bias=False)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, spatial, discharge):
        raw = self.head(self.local(spatial) + self.release(discharge).unsqueeze(1))
        return raw[..., 0].sigmoid(), F.softplus(raw[..., 1])


def encode_schedule(values, resolution="daily"):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim not in (2, 3) or values.shape[-2] != 72:
        raise ValueError("Expected 72 ordered hourly values per branch.")
    if np.isinf(values).any() or np.any(values < 0):
        raise ValueError("Discharge must be nonnegative or missing.")
    if resolution == "hourly":
        hours = values.reshape(-1, 72, values.shape[-1]).copy()
        for event in hours:
            for column in event.T:
                missing = np.flatnonzero(np.isnan(column))
                if len(missing):
                    if missing[0] == 0 or missing[-1] == 71 or np.any(np.diff(missing) == 1):
                        raise ValueError("Only isolated interior gaps can be interpolated.")
                    column[missing] = (column[missing - 1] + column[missing + 1]) / 2
        return np.log1p(hours / 100).reshape(len(hours), -1)
    if resolution != "daily":
        raise ValueError(f"Unknown discharge resolution: {resolution}")
    # Oldest day first. A missing hourly record contributes no measured discharge.
    days = np.asarray(values, dtype=np.float32).reshape(-1, 3, 24, values.shape[-1])
    valid = np.isfinite(days)
    count = valid.sum(axis=2)
    if (count == 0).any() or (days[valid] < 0).any():
        raise ValueError("Each branch needs nonnegative data in every 24-hour window.")
    means = np.nansum(days, axis=2) / count
    # Fixed physical scaling preserves contrasts between two historical hydrographs.
    return np.log1p(means / 100).reshape(len(days), -1).astype(np.float32)


def spatial_inputs(data, split, device):
    n = len(split)
    cover = data["landcover_code"]
    names = ["elevation_m", "before_vv_db", "before_vv_missing", *data["rain_channel"],
             "rain_missing", "cover_missing"]
    codes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    names.extend(f"cover_{code}" for code in codes)
    rows = []
    for vv, rain in zip(data["vv_before_db"], data["rain_mm"]):
        rows.append(np.column_stack([
            data["elevation_m"], vv, ~np.isfinite(vv), rain, ~np.isfinite(rain).all(axis=1),
            ~data["landcover_valid"], *[(cover == code) & data["landcover_valid"] for code in codes],
        ]).astype(np.float32))
    x, stats = normalize(np.concatenate(rows), np.tile(split == 0, len(rows)))
    x = torch.as_tensor(x.reshape(len(rows), n, -1), device=device)
    edges = data["edge_index"]
    a, b = edges
    adjacency = mean_adjacency(edges[:, (split[a] == split[b]) & (split[a] >= 0)], n, device)
    return torch.stack([torch.cat([s, torch.sparse.mm(adjacency, s)], dim=1) for s in x]), names, stats


def loss_on(predictions, targets, masks):
    frac, depth = predictions
    obs, est = targets
    exact, detected, valid_depth = masks
    # The 2024 polygons give support for mapped water only. Penalize undercoverage.
    return (F.mse_loss(frac[exact], obs[exact]) + F.smooth_l1_loss(depth[valid_depth], est[valid_depth])
            + 0.25 * F.relu(obs[detected] - frac[detected]).square().mean())


def fit(spatial, discharge, targets, masks, args, *, report_epochs=False):
    torch.manual_seed(args.seed)
    model = ReleaseGraphModel(spatial.shape[-1], discharge.shape[-1]).to(spatial.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        train_loss = loss_on(model(spatial, discharge), targets, masks[0])
        train_loss.backward()
        optimizer.step()
        with torch.no_grad():
            prediction = model(spatial, discharge)
            validation = float(loss_on(prediction, targets, masks[1]))
        if not np.isfinite(validation):
            raise ValueError("Non-finite validation loss.")
        history.append((epoch, float(train_loss.detach()), validation))
        if validation < best:
            best, best_epoch = validation, epoch
            state = copy.deepcopy(model.state_dict())
        if report_epochs:
            exact, _, valid_depth = masks[1]
            fraction_mae = (prediction[0][exact] - targets[0][exact]).abs().mean().item() * 100
            depth_mae = (prediction[1][valid_depth] - targets[1][valid_depth]).abs().mean().item()
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | train loss {history[-1][1]:.5f} | "
                  f"val loss {validation:.5f} | val MAE ngập {fraction_mae:.2f} điểm % | "
                  f"val MAE sâu {depth_mae:.3f} m | tốt nhất {best_epoch:03d}", flush=True)
        if epoch - best_epoch >= args.patience:
            if report_epochs:
                print(f"Dừng sớm sau {args.patience} epoch không cải thiện validation loss.", flush=True)
            break
    model.load_state_dict(state)
    model.eval()
    return model, best_epoch, history


def external_schedule(path, data, event):
    frame = pd.read_csv(path)
    times = pd.DatetimeIndex(pd.to_datetime(frame["timestamp_ict"], utc=True))
    expected = pd.DatetimeIndex(pd.to_datetime(data["release_timestamp_ict"][event], utc=True))
    if not times.equals(expected):
        raise ValueError("Expected the same 72 ordered hourly timestamps as the 2025 reference.")
    values = frame[data["release_channel"].tolist()].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("The scenario needs finite, nonnegative discharge on every branch.")
    return values


def run_pairs(args, *, report_epochs=False):
    path = args.data or PAIRS
    resolution = getattr(args, "release_resolution", "daily")
    folder = "flood200m_release_trial" if resolution == "daily" else "flood200m_release_hourly"
    output = args.output or ROOT / "outputs" / folder
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    events = data["event_id"].tolist()
    ref = events.index("october_2025")
    kinds = data["extent_label_kind"]
    domain = kinds[ref] == 1
    east = data["pos_m"][:, 0]
    boundary1, boundary2 = np.quantile(east[domain], [0.55, 0.75])
    split = np.full(len(east), -1, dtype=np.int8)
    split[east < boundary1 - 400] = 0
    split[(east > boundary1 + 400) & (east < boundary2 - 400)] = 1
    split[east > boundary2 + 400] = 2
    spatial, names, stats = spatial_inputs(data, split, device)
    q = data["release_m3s"].copy()
    q[~data["release_valid"]] = np.nan
    encoded = torch.as_tensor(encode_schedule(q, resolution), device=device)
    fraction = data["mapped_flood_fraction"]
    depth = data["estimated_max_depth_m"]
    targets = tuple(torch.as_tensor(y, device=device) for y in (fraction, depth))
    masks = [tuple(torch.as_tensor((split == s) & mask, device=device)
                   for mask in (kinds == 1, kinds == 2, data["depth_valid"])) for s in (0, 1)]
    if any(not mask.any() for group in masks for mask in group):
        raise ValueError("A spatial partition lacks supervision for one loss term.")
    alt = external_schedule(args.scenario_csv, data, ref) if args.scenario_csv else None
    output.mkdir(parents=True, exist_ok=True)
    metrics, logs = {}, []
    no_release = encoded.new_zeros((len(events), 3 * q.shape[-1]))
    for label, discharge in [("no_release", no_release), ("with_release", encoded)]:
        if report_epochs:
            schedule = "theo giờ" if resolution == "hourly" else "trung bình 24 giờ"
            variant = "có lịch xả" if label == "with_release" else "không có lịch xả"
            print(f"\nLượt {schedule} · {variant} · {device}", flush=True)
        model, epoch, log = fit(spatial, discharge, targets, masks, args, report_epochs=report_epochs)
        logs.extend((label, *row) for row in log)
        with torch.no_grad():
            f, d = [v.cpu().numpy() for v in model(spatial, discharge)]
        held = (split == 2) & domain
        deep = (split == 2) & data["depth_valid"][ref]
        metrics[label] = {
            "best_epoch": epoch, "test_cells": int(held.sum()), "depth_test_cells": int(deep.sum()),
            "fraction_pp_at_10pct": scores(fraction[ref, held], f[ref, held], 0.1, 100),
            "depth_m_at_5cm": scores(depth[ref, deep], d[ref, deep], 0.05, 1),
            "test_area_pred_km2": float(np.sum(f[ref, held] * data["area_m2"][held]) / 1e6),
            "test_area_reference_km2": float(np.sum(fraction[ref, held] * data["area_m2"][held]) / 1e6),
        }
        print(label, "best epoch", epoch, flush=True)
    torch.save({"state_dict": model.state_dict(), "spatial_features": names,
                "normalization": stats, "release_channels": data["release_channel"].tolist(),
                "release_resolution": resolution,
                "split_easting_m": [boundary1, boundary2], "seed": args.seed}, output / "release_model.pt")
    scenarios = [("historical", q[ref]), ("all_x0.8", q[ref] * 0.8), ("all_x1.2", q[ref] * 1.2)]
    if alt is not None:
        scenarios.append(("custom", alt))
    summary = []
    cells = pd.DataFrame({"cell_id": data["cell_id"][domain], "easting_m": east[domain],
                          "northing_m": data["pos_m"][domain, 1], "split": split[domain],
                          "reference_fraction": fraction[ref, domain], "reference_cell_max_depth_m": depth[ref, domain]})
    # Every scenario uses the same cells and the same 2025 weather and pre-event SAR.
    with torch.no_grad():
        for label, schedule in scenarios:
            values = torch.as_tensor(encode_schedule(schedule, resolution), device=device)
            f, d = [v[0, domain].cpu().numpy() for v in model(spatial[ref:ref + 1], values)]
            cells[f"{label}_fraction"] = f
            cells[f"{label}_cell_max_depth_m"] = d
            summary.append((label, float(f @ data["area_m2"][domain] / 1e6), float(d.mean()),
                            float(np.quantile(d, 0.95))))
        base = cells["historical_fraction"].to_numpy()
        probes = {}
        for i, channel in enumerate(data["release_channel"]):
            altered = q[ref].copy()
            altered[:, i] *= 1.2
            probes[str(channel)] = altered
        # Preserve each day's volume while testing sensitivity to the order of the hours.
        probes["reverse_hours_within_day"] = q[ref].reshape(3, 24, -1)[:, ::-1].reshape(72, -1)
        changes = []
        for name, altered in probes.items():
            inp = torch.as_tensor(encode_schedule(altered, resolution), device=device)
            fractions, _ = model(spatial[ref:ref + 1], inp)
            delta = fractions[0, domain].cpu().numpy() - base
            changes.append((name, float(delta @ data["area_m2"][domain] / 1e6),
                            float(np.abs(delta).mean() * 100)))
    pd.DataFrame(changes, columns=["probe", "area_change_km2", "mean_absolute_cell_change_pp"]).to_csv(
        output / "schedule_sensitivity.csv", index=False)
    pd.DataFrame(summary, columns=["scenario", "area_km2", "mean_cell_max_depth_m",
                                   "p95_cell_max_depth_m"]).to_csv(output / "scenarios.csv", index=False)
    cells.to_csv(output / "cell_predictions.csv", index=False)
    pd.DataFrame(logs, columns=["model", "epoch", "train_loss", "validation_loss"]).to_csv(
        output / "training_history.csv", index=False)
    (output / "metrics.json").write_text(json.dumps({
        "device": str(device), "events": events, "seed": args.seed, "domain_cells": int(domain.sum()),
        "release_resolution": resolution, "release_features": encoded.shape[-1],
        "evaluation": "Spatial holdout within the 2025 event. Both events contribute to training.",
        "test": metrics,
    }, indent=2), encoding="utf-8")
    print(output)
