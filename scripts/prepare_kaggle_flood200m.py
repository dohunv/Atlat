"""Build the one-event Vu Gia–Thu Bon flood-fraction dataset for Kaggle."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import rasterio
from rasterio.warp import transform

from prepare_imerg_202510 import RAW, ROOT, TIMES, read_native_rain


PILOT = ROOT / "data/processed/pilot_2025"
GRAPH = ROOT / "outputs/downstream_graph/graph.npz"
LABEL = PILOT / "flood_labels/EMSR848_DaNang_observed_flood_reference_20m.tif"
SAR = PILOT / "satellite/sentinel1_boundary_pair/20251016_VV_gamma0_20m.tif"
OUTPUT = ROOT / "exports/kaggle"
SLUG = "vgtb-flood-200m"
CRS = "EPSG:32649"
ISSUE = "2025-10-28T00:00:00+07:00"
TARGET = "2025-10-28T05:36:08+07:00"
COVER_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)


def cell_pixels(source, xy):
    """Return 10 × 10 source pixels per cell, and the index of each contained cell."""
    if source.crs.to_string() != CRS or not np.allclose(source.res, (20, 20)):
        raise ValueError(f"Expected a 20 m raster in {CRS}: {source.name}")
    cols, rows = (~source.transform) * (xy[:, 0], xy[:, 1])
    starts = np.rint(np.column_stack([rows - 5, cols - 5])).astype(int)
    if not np.allclose(starts, np.column_stack([rows - 5, cols - 5])):
        raise ValueError(f"Source pixels must align with the 200 m cell boundaries: {source.name}")
    top, left = starts.T
    inside = np.flatnonzero((top >= 0) & (left >= 0) &
                            (top + 10 <= source.height) & (left + 10 <= source.width))
    offset = np.arange(10)
    raster = source.read(1, masked=True)
    pixels = raster[top[inside, None, None] + offset[None, :, None],
                    left[inside, None, None] + offset[None, None, :]]
    return inside, pixels


def flood_labels(xy):
    with rasterio.open(LABEL) as src:
        ix, pixels = cell_pixels(src, xy)
    full = ~np.ma.getmaskarray(pixels).any(axis=(1, 2))
    complete = np.asarray(pixels[full])
    if not np.isin(complete, [0, 1]).all():
        raise ValueError("The reference raster must contain 0, 1 or NoData.")
    return ix[full], complete.mean(axis=(1, 2), dtype=np.float32)


def sar_feature(xy, path=SAR):
    with rasterio.open(path) as src:
        ix, pixels = cell_pixels(src, xy)
    pixels = np.ma.masked_less_equal(pixels, 0)
    vv_db = np.full(len(xy), np.nan, dtype=np.float32)
    vv_db[ix] = (10 * np.ma.log10(pixels.mean(axis=(1, 2)))).filled(np.nan)
    return vv_db


def rainfall_features(xy):
    rates, affine, source = read_native_rain(RAW)
    lon, lat = transform(CRS, "EPSG:4326", xy[:, 0], xy[:, 1])
    col, row = (~affine) * (np.asarray(lon), np.asarray(lat))
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    if np.any((col < 0) | (col >= rates.shape[2]) | (row < 0) | (row >= rates.shape[1])):
        raise ValueError("The native IMERG crop does not contain all labeled cell centers.")
    # End 24 hours before the assumed issue time. NetCDF stamps mark interval starts.
    end = np.datetime64("2025-10-26T17:00")  # 27 October 00:00 in Vietnam
    windows = []
    for day in (1, 2):
        start = end - np.timedelta64(day, "D")
        select = (TIMES >= start) & (TIMES < end)
        if select.sum() != 48 * day:
            raise ValueError("The IMERG window is incomplete.")
        windows.append((rates[select].sum(axis=0) * 1800)[row, col])
    return windows, source


def build(output):
    with np.load(GRAPH, allow_pickle=False) as graph:
        metadata = json.loads(graph["metadata_json"].item())
        if metadata["geometry"]["cell_size_m"] != 200 or metadata["crs"] != CRS:
            raise ValueError("This experiment expects the project’s 200 m square grid.")
        xy_all = graph["pos_m"]
        ids, fraction = flood_labels(xy_all)
        xy = xy_all[ids]
        remap = np.full(len(xy_all), -1, dtype=np.int32)
        remap[ids] = np.arange(len(ids))
        edges = remap[graph["edge_index"]]
        edges = edges[:, (edges >= 0).all(axis=0)]
        cover = graph["landcover_code"][ids]
        elevation = graph["elevation_m"][ids]
        cell_ids = graph["cell_id"][ids]

    rain, rain_source = rainfall_features(xy)
    vv = sar_feature(xy)
    columns = ["elevation_m", "sentinel1_vv_before_db", "sentinel1_vv_missing",
               "imerg_previous_24h_mm", "imerg_previous_48h_mm"]
    features = [elevation, vv, ~np.isfinite(vv), *rain]
    for code in COVER_CODES:
        columns.append(f"worldcover_{code}")
        features.append(cover == code)
    columns.append("worldcover_other_or_missing")
    features.append(~np.isin(cover, COVER_CODES))
    x = np.column_stack(features).astype(np.float32)

    # Cut by easting using only geometry. Hold a buffer around the two split lines.
    easting = xy[:, 0]
    first, second = np.quantile(easting, [0.55, 0.75])
    buffer_m = 400
    split = np.full(len(x), -1, dtype=np.int8)
    split[easting < first - buffer_m] = 0
    split[(easting > first + buffer_m) & (easting < second - buffer_m)] = 1
    split[easting > second + buffer_m] = 2
    a, b = edges
    keep = (split[a] >= 0) & (split[a] == split[b])
    edges = edges[:, keep]
    groups = {"train": 0, "validation": 1, "test": 2, "buffer": -1}
    counts = {}
    for name, code in groups.items():
        y = fraction[split == code]
        counts[name] = {"cells": len(y), "cells_with_observed_flood": int((y > 0).sum())}
        if code >= 0 and (not (y > 0).any() or not (y == 0).any()):
            raise ValueError(f"Split {name} needs both cells with and without observed flooding.")

    output.mkdir(parents=True, exist_ok=True)
    folder = output / SLUG
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / "vgtb_flood_200m.npz", x=x, flood_fraction=fraction,
                            split=split, edge_index=edges, xy_m=xy, cell_id=cell_ids,
                            feature_names=np.asarray(columns))
        manifest = {
            "format_version": 1, "issue_time": ISSUE, "label_time": TARGET, "crs": CRS,
            "cell_size_m": 200, "target": "Fraction of each cell mapped as flooded by EMSR848 AOI03",
            "validity_rule": "All 100 source pixels of a 200 m cell must carry a valid label.",
            "graph_cells_before_label_mask": len(xy_all), "labeled_cells": len(x),
            "edges_within_splits": edges.shape[1], "feature_names": columns,
            "split_counts": counts, "split_lines_easting_m": [first, second], "buffer_m": buffer_m,
            "split_codes": groups, "rain_source_metadata": rain_source,
            "rain_end_local_exclusive": "2025-10-27T00:00:00+07:00",
            "sources": {
                "graph": GRAPH.relative_to(ROOT).as_posix(),
                "label": LABEL.relative_to(ROOT).as_posix(),
                "sentinel1_before": SAR.relative_to(ROOT).as_posix(),
                "rain": RAW.relative_to(ROOT).as_posix(),
                "label_attribution": "European Union, Copernicus EMS, EMSR848 AOI03 DEL v1",
                "label_url": "https://mapping.emergency.copernicus.eu/activations/EMSR848/",
                "imerg_latency_url": "https://gpm.nasa.gov/resources/faq/what-determines-latency-imerg",
            },
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        names = ["vgtb_flood_200m.npz", "manifest.json"]
        archive = staging / f"{SLUG}.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zip_file:
            for name in names:
                zip_file.write(staging / name, arcname=name)
        for name in names:
            (staging / name).replace(folder / name)
        archive.replace(output / archive.name)
    print(json.dumps(counts, indent=2))
    print(f"Kaggle upload: {output / archive.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args().output)
