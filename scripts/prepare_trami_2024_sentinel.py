"""Fetch the matching-orbit Sentinel-1 RTC pair for Trami over Vu Gia–Thu Bon."""

import json
from concurrent.futures import ThreadPoolExecutor

from rasterio.errors import RasterioIOError

from prepare_sentinel1_map import ROOT, SCALE, crop_scene, study_grid


OUT = ROOT / "data/processed/trami_2024/satellite"
SCENES = {
    "20241016": "S1A_IW_GRDH_1SDV_20241016T105654_20241016T105719_056127_06DE46",
    "20241028": "S1A_IW_GRDH_1SDV_20241028T105654_20241028T105719_056302_06E538",
}


def download_scene(day, scene, bounds, cells):
    try:
        return crop_scene(day, scene, bounds, cells, OUT, reuse=True)
    except RasterioIOError:
        print(f"{day}: retrying the radar crop with serial byte ranges", flush=True)
        return crop_scene(day, scene, bounds, cells, OUT, serial_ranges=True, reuse=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bounds, cells = study_grid()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(download_scene, day, item, bounds, cells) for day, item in SCENES.items()]
        scenes = [future.result() for future in results]
    if {(row["orbit"], row["direction"]) for row in scenes} != {(55, "ascending")}:
        raise ValueError("Expected both Trami images on ascending relative orbit 55.")
    manifest = {
        "crs": "EPSG:32649", "resolution_m": SCALE, "bounds": list(bounds), "cells": cells,
        "quantity": "VV gamma0 linear", "scenes": scenes,
    }
    destination = OUT / "pair.json"
    staged = destination.with_suffix(".part")
    staged.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(destination)


if __name__ == "__main__":
    main()
