"""Export an SI HEC-RAS 2D plan result without mixing geometry and result indices."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np


GEOMETRY = "Geometry/2D Flow Areas"
SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
ICT = timezone(timedelta(hours=7))


def text(value):
    return value.decode("ascii").strip("\x00 ") if isinstance(value, bytes) else str(value).strip()


def timestamps(series, start, end, interval):
    if "Time Date Stamp" not in series:
        raise ValueError("The HDF does not provide a time stamp for each result row.")
    stamps = []
    for value in series["Time Date Stamp"][:].ravel():
        label = text(value)
        day, clock = label.split()
        midnight = clock.startswith("24:00:00")
        clock = "00" + clock[2:] if midnight else clock
        pattern = "%d%b%Y %H:%M:%S.%f" if "." in clock else "%d%b%Y %H:%M:%S"
        stamp = datetime.strptime(f"{day} {clock}", pattern).replace(tzinfo=ICT)
        stamps.append(stamp + timedelta(days=int(midnight)))
    step = timedelta(minutes=interval)
    count = (end - start) // step + 1
    if not stamps or stamps[0] != start or stamps[-1] != end or len(stamps) != count:
        raise ValueError("This HDF does not cover the full requested simulation window.")
    if any(b - a != step for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Missing, duplicated or irregular result times.")
    return np.asarray([value.isoformat() for value in stamps])


def read_series(group, name, rows, columns):
    data = group[name][:]
    if data.ndim != 2 or data.shape[0] != rows or data.shape[1] < columns:
        raise ValueError(f"{group[name].name} has unexpected dimensions {data.shape}.")
    data = data[:, :columns].astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains missing or non-finite values.")
    return data


def storage_volume(wse, geometry, n):
    info = geometry["Cells Volume Elevation Info"][:n]
    values = geometry["Cells Volume Elevation Values"][:]
    area = geometry["Cells Surface Area"][:n].reshape(-1)
    if info.shape != (n, 2) or area.shape != (n,) or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Elevation-volume tables do not match the physical cell count.")
    volume = np.empty_like(wse)
    for i, (offset, count) in enumerate(info):
        if offset < 0 or count < 2 or offset + count > len(values):
            raise ValueError(f"Invalid elevation-volume table indices for RAS cell {i}.")
        z, v = values[offset:offset + count].astype(np.float64).T
        if (len(z) < 2 or not np.isfinite(z).all() or not np.isfinite(v).all()
                or np.any(np.diff(z) <= 0) or np.any(np.diff(v) < -1e-4)
                or abs(v[0]) > 1e-4 or not np.isfinite(area[i]) or area[i] <= 0):
            raise ValueError(f"Invalid elevation-volume curve for RAS cell {i}.")
        levels = wse[:, i]
        volume[:, i] = (np.interp(levels, z, v, left=0, right=v[-1])
                        + np.maximum(levels - z[-1], 0) * area[i])
    return volume


def export(args):
    with h5py.File(args.hdf, "r") as hdf:
        units = text(hdf.attrs.get("Units System", ""))
        if units.lower() not in {"si", "si units", "metric"}:
            raise ValueError(f"Expected an SI plan HDF, got {units!r}.")
        if SERIES not in hdf:
            raise ValueError("No HEC-RAS Base Output time series. Select a completed plan HDF.")
        base = hdf[SERIES]
        start = datetime.fromisoformat(args.start).replace(tzinfo=ICT)
        end = datetime.fromisoformat(args.end).replace(tzinfo=ICT)
        time = timestamps(base, start, end, args.interval_minutes)
        geometry = hdf[f"{GEOMETRY}/{args.area}"]
        result = base[f"2D Flow Areas/{args.area}"]
        row, = [item for item in hdf[f"{GEOMETRY}/Attributes"][:]
                if text(item["Name"]) == args.area]
        n = int(row["Cell Count"])
        if n <= 0:
            raise ValueError("The selected 2D area has no solver cells.")
        xy = geometry["Cells Center Coordinate"][:n]
        area = geometry["Cells Surface Area"][:n].reshape(-1)
        neighbors = geometry["Faces Cell Indexes"][:].astype(np.int32)
        normals = geometry["Faces NormalUnitVector and Length"][:]
        interior = np.flatnonzero(((neighbors >= 0) & (neighbors < n)).all(axis=1))
        edges = neighbors[interior]
        if (len(interior) == 0 or xy.shape != (n, 2) or not np.isfinite(xy).all()
                or area.shape != (n,) or not np.isfinite(area).all() or (area <= 0).any()
                or not np.isfinite(normals).all()):
            raise ValueError("Incomplete 2D geometry.")
        direction = np.einsum("ij,ij->i", xy[edges[:, 1]] - xy[edges[:, 0]], normals[interior, :2])
        if np.any(direction <= 0):
            raise ValueError("Could not verify native face orientation from cell centers and face normals.")
        if "Face Flow" not in result:
            raise ValueError("Face Flow is absent. Enable it in the plan HDF5 output options and rerun.")
        if result["Face Flow"].shape != (len(time), len(neighbors)):
            raise ValueError("Face Flow columns do not match RAS face IDs.")
        flow = read_series(result, "Face Flow", len(time), len(neighbors))
        if np.any(np.abs(flow) > 1e12):
            raise ValueError("Face Flow contains a missing-data sentinel or unreasonable values.")
        wse = read_series(result, "Water Surface", len(time), n)
        bottom = geometry["Cells Minimum Elevation"][:n].reshape(-1)
        if not np.isfinite(bottom).all() or np.any(np.abs(bottom) > 1e5) or np.any(wse > 1e5):
            raise ValueError("Unexpected bed elevation or water surface values.")
        depth_field = next((key for key in ("Cell Invert Depth", "Cell Depth") if key in result), None)
        if depth_field is None:
            depth = np.maximum(wse - bottom, 0)
            depth_field = "max(water_surface - minimum_cell_elevation, 0)"
        else:
            depth = read_series(result, depth_field, len(time), n)
        volume_field = "Cell Volume"
        if volume_field in result:
            volume = read_series(result, volume_field, len(time), n)
        else:
            volume = storage_volume(wse, geometry, n)
            volume_field = "interpolated HEC-RAS elevation-volume curve at water-surface elevation"
        if (not np.isfinite(volume).all() or (depth < 0).any() or (volume < 0).any()
                or np.any(depth > 1e5) or np.any(volume > 1e15)):
            raise ValueError("Depth or cell volume contains invalid values.")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_hdf": str(args.hdf.resolve()), "flow_area": args.area,
        "start": time[0], "end": time[-1], "interval_minutes": args.interval_minutes,
        "timestamps": len(time), "cells": n, "faces": len(neighbors), "interior_faces": len(interior),
        "depth_source": depth_field, "volume_source": volume_field,
        "face_flow_source": "native HEC-RAS Face Flow, signed in face-normal direction",
        "edge_index": "0-based HEC-RAS cells, ordered in the native face-normal direction",
        "face_ids": "0-based RAS face indices, including boundary faces; ghost cell IDs are preserved",
        "quality_status": "structural export verified; input assumptions and calibration evaluated separately",
    }
    with TemporaryDirectory(dir=args.output) as temp:
        temp = Path(temp)
        np.savez_compressed(
            temp / "hydraulic_series.npz", time_local=time,
            cell_id=np.arange(n, dtype=np.int32), xy=xy, cell_minimum_elevation_m=bottom,
            cell_surface_area_m2=area,
            depth_m=depth, volume_m3=volume, face_id=np.arange(len(neighbors), dtype=np.int32),
            face_cells=neighbors, face_normal_xy=normals[:, :2], face_length_m=normals[:, 2],
            face_flow_m3s=flow, interior_face_id=interior, edge_index=edges.T,
            max_depth_m=depth.max(axis=0),
        )
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in ("hydraulic_series.npz", "manifest.json"):
            (temp / name).replace(args.output / name)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--area", default="VGTB 2D")
    parser.add_argument("--start", default="2025-10-25T00:00:00", help="Local start time, UTC+7.")
    parser.add_argument("--end", default="2025-11-01T00:00:00", help="Local end time, UTC+7.")
    parser.add_argument("--interval-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.interval_minutes < 1:
        parser.error("The result interval must be positive.")
    if datetime.fromisoformat(args.end) <= datetime.fromisoformat(args.start):
        parser.error("The end time must follow the start time.")
    export(args)
