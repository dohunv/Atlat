"""Crop terrain-corrected VV to one common 20 m grid for the four-dam map."""
import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import certifi
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

from download_sentinel1_pair import CATALOG, ROOT, SCENES, signed

OUT = ROOT / "data/processed/pilot_2025/satellite/sentinel1_boundary_pair"
GRAPH = ROOT / "outputs/downstream_graph"
SCALE = 20


def study_grid():
    with np.load(GRAPH / "graph.npz", allow_pickle=False) as graph:
        positions = graph["pos_m"]
        ids = dict(zip(graph["cell_id"], positions))
        meta = json.loads(str(graph["metadata_json"]))
        if meta["crs"] != "EPSG:32649" or meta["geometry"]["mode"] != "pilot_square_grid":
            raise ValueError("Expected the UTM 49N pilot grid")
        half = meta["geometry"]["cell_size_m"] / 2
        boundary = set(graph["cell_id"][graph["is_boundary"]])
    with (GRAPH / "boundary_candidates.csv").open(encoding="utf-8-sig") as stream:
        cells = {}
        for row in csv.DictReader(stream):
            cell = row["cell_id"]
            if cell:
                if cell not in boundary:
                    raise ValueError(f"Unknown boundary candidate {cell}")
                cells[cell] = dict(system=row["release_id"].split("_")[1], xy=ids[cell].tolist(), half=half)
    if {v["system"] for v in cells.values()} != {"VG", "TB"}:
        raise ValueError("Missing boundary candidate for one of the river systems")
    west, south = np.floor((positions.min(axis=0) - half - 1000) / SCALE) * SCALE
    east, north = np.ceil((positions.max(axis=0) + half + 1000) / SCALE) * SCALE
    return (west, south, east, north), cells


def crop_scene(day, scene, bounds, cells, out=OUT, serial_ranges=False, reuse=False):
    url = f"{CATALOG}/sentinel-1-rtc/items/{scene}_rtc"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    item = response.json()
    props = item["properties"]
    west, south, east, north = bounds
    shape = (round((north-south)/SCALE), round((east-west)/SCALE))
    affine = from_origin(west, north, SCALE, SCALE)
    path = out / f"{day}_VV_gamma0_20m.tif"
    cached = reuse and path.is_file()
    if cached:
        with rasterio.open(path) as src:
            if (src.crs.to_epsg() != 32649 or src.transform != affine or src.shape != shape
                    or src.tags().get("source") != url):
                raise ValueError(f"Cached radar crop does not match the requested scene and grid: {path}")
            band = src.read(1, masked=True)
    else:
        href = item["assets"]["vv"]["href"]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3",
                          GDAL_HTTP_TIMEOUT="90", CURL_CA_BUNDLE=certifi.where(),
                          GDAL_HTTP_MULTIRANGE="SERIAL" if serial_ranges else "YES",
                          GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="NO" if serial_ranges else "YES",
                          VSI_CACHE="FALSE" if serial_ranges else "TRUE"):
            with rasterio.open("/vsicurl/" + signed(href)) as src:
                if src.crs.to_epsg() != 32649 or src.res != (10, 10):
                    raise ValueError("Unexpected RTC reference grid")
                window = from_bounds(*bounds, src.transform)
                band = src.read(1, window=window, out_shape=shape, masked=True,
                                resampling=Resampling.average, boundless=True)
    values = band.filled(np.nan)
    valid = np.isfinite(values) & (values > 0)
    coverage = {}
    for cell, meta in cells.items():
        x, y = meta["xy"]
        h = meta["half"]
        window = from_bounds(x-h, y-h, x+h, y+h, affine)
        pixels = valid[window.toslices()]
        coverage[cell] = {"valid": int(pixels.sum()), "total": int(pixels.size)}
        if not pixels.size or not pixels.all():
            raise ValueError(f"{day}: missing radar samples in {cell}")
    start = datetime.fromisoformat(props["start_datetime"].replace("Z", "+00:00"))
    local_time = start.astimezone(timezone(timedelta(hours=7)))
    if not cached:
        out.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path.with_suffix(".part"), "w", driver="GTiff", width=shape[1], height=shape[0],
                           count=1, dtype="float32", crs="EPSG:32649", transform=affine, nodata=-32768,
                           tiled=True, compress="deflate", predictor=3) as dst:
            dst.write(np.where(valid, values, -32768).astype("float32"), 1)
            dst.set_band_description(1, "RTC gamma0 VV (linear power)")
            dst.update_tags(source=url, acquisition_utc=props["start_datetime"],
                            acquisition_local=local_time.isoformat())
        os.replace(path.with_suffix(".part"), path)
    print(f"{day}: {shape}, valid pixels per cell: {coverage}", flush=True)
    return dict(file=path.name, rtc_item=url, grd_item=f"{CATALOG}/sentinel-1-grd/items/{scene}",
                product=props.get("s1:product_identifier", scene), start_utc=props["start_datetime"],
                center_utc=props.get("datetime"), end_utc=props.get("end_datetime"),
                local_label=local_time.strftime("%d/%m/%Y · %H:%M"), orbit=props["sat:relative_orbit"],
                direction=props["sat:orbit_state"], coverage=coverage)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bounds, cells = study_grid()
    scenes = [crop_scene(day, scene, bounds, cells) for day, scene in SCENES.items()]
    if len({(scene["orbit"], scene["direction"]) for scene in scenes}) != 1:
        raise ValueError("Expected matching relative orbits and pass directions")
    manifest = dict(crs="EPSG:32649", resolution_m=SCALE, bounds=list(bounds), cells=cells,
                    quantity="VV gamma0 linear", scenes=scenes)
    path = OUT / "pair.json"
    path.with_suffix(".part").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(path.with_suffix(".part"), path)


if __name__ == "__main__":
    main()
