"""Prepare October 2025 observations, source releases and GIS layers for a future HEC-RAS run."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pydsstools.heclib.dss import HecDss
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PILOT = ROOT / "data/processed/pilot_2025"
EVENT = RAW / "Data chạy hecras 72h"
CRS = "EPSG:32649"
TZ = "Asia/Ho_Chi_Minh"
START = "2025-10-25 00:00"
END = "2025-11-01 00:00"
SITES = {"AV": "avuong", "DM": "dakmi4", "SB": "songbung4", "ST": "songtranh2"}
RELEASE_COLUMNS = [f"{site}_Q_{part}_m3s" for site in SITES for part in ("may", "tran")]


def prepare_series(out):
    times = pd.date_range(START, END, freq="h", tz=TZ)
    verified = pd.read_csv(PILOT / "discharge_4_dams_72h_verified.csv")
    verified.index = pd.DatetimeIndex(verified["timestamp"]).tz_localize(TZ)
    pd.testing.assert_index_equal(verified.index, times[:72], check_names=False)

    history = pd.read_csv(PILOT / "hydropower_clean_unresolved_flags_2024_2026.csv.gz")
    history.index = pd.DatetimeIndex(history["timestamp"]).tz_localize(TZ)
    history = history[RELEASE_COLUMNS].reindex(times)
    overlap = history.loc[verified.index].notna()
    errors = (history.loc[verified.index, RELEASE_COLUMNS] - verified[RELEASE_COLUMNS]).abs()
    if (errors[overlap] > 1e-6).any().any():
        raise ValueError("Source releases disagree on the overlapping timestamps.")
    release = verified[RELEASE_COLUMNS].combine_first(history).reindex(times)
    flags = pd.read_csv(PILOT / "hydropower_quality_flags.csv")
    for row in flags.itertuples(index=False):
        t = pd.Timestamp(row.timestamp, tz=TZ)
        if t in times and row.variable in RELEASE_COLUMNS:
            release.loc[t, row.variable] = np.nan
    if not np.isfinite(release.to_numpy()).all() or (release < 0).any().any():
        raise ValueError("Source releases contain gaps or invalid values in the event window.")

    source_label = pd.Series("historical_qc", index=times)
    source_label.loc[verified.index] = "verified_72h"
    totals = pd.DataFrame(index=times)
    for site, name in SITES.items():
        totals[site] = release[f"{site}_Q_may_m3s"] + release[f"{site}_Q_tran_m3s"]
        raw = pd.read_csv(EVENT / "discharge/4_dap_25_27" / f"inflow_{name}_25_27_oct2025.csv")
        midnight = raw["DateTime"].str.endswith(" 24:00")
        clock = raw["DateTime"].str.replace(r" 24:00$", " 00:00", regex=True)
        index = pd.DatetimeIndex(pd.to_datetime(clock, format="%d%b%Y %H:%M")).tz_localize(TZ)
        index += pd.to_timedelta(midnight.to_numpy(dtype=int), unit="D")
        pd.testing.assert_index_equal(index, times[:73], check_names=False)
        np.testing.assert_allclose(totals.loc[index, site], raw["Flow_m3s"], atol=1e-6, rtol=0)
    source_label.iloc[72] = "historical_qc_totals_confirmed_by_72h_endpoint"

    releases = pd.DataFrame({
        "AV_to_VG_m3s": totals["AV"], "DM_spill_to_VG_m3s": release["DM_Q_tran_m3s"],
        "DM_turbine_to_TB_m3s": release["DM_Q_may_m3s"], "SB_to_VG_m3s": totals["SB"],
        "ST_to_TB_m3s": totals["ST"], "source": source_label,
    })
    releases.to_csv(out / "dam_releases_at_source.csv", index_label="timestamp", float_format="%.6f")

    stage = pd.read_csv(PILOT / "observed_stage_202510.csv")
    stage.index = pd.DatetimeIndex(pd.to_datetime(stage.pop("timestamp"), utc=True)).tz_convert(TZ)
    if not stage.index.is_unique or not stage.index.isin(times).all():
        raise ValueError("Observation dates duplicate or fall outside the chosen timeline.")
    stage["source_page"] = stage["source_page"].astype("Int64")
    stage.reindex(times).to_csv(out / "station_stage_observed.csv", index_label="timestamp")
    return {
        "start_local": times[0].isoformat(), "end_local": times[-1].isoformat(),
        "source_release_samples": len(times), "source_release_hour_intervals": len(times)-1,
        "verified_72h_samples": len(verified), "shared_verified_history_samples": int(overlap.all(axis=1).sum()),
        "historical_extension_samples": len(times)-len(verified),
        "station_stage_timestamps": len(stage), "station_stage_valid": stage.drop(columns="source_page").count().to_dict(),
        "release_timezone_assumed": "UTC+7", "station_stage_vertical_datum": None,
    }


def prepare_spatial(out):
    aoi_file = "EMSR848_AOI03_DEL_PRODUCT_areaOfInterestA_v1.json"
    with ZipFile(PILOT / "flood_labels/EMSR848_DaNang_product.zip") as archive:
        features = json.loads(archive.read(aoi_file))["features"]
    aoi = gpd.GeoDataFrame.from_features(features, crs="OGC:CRS84").to_crs(CRS)[["geometry"]]
    original = gpd.read_file(next((EVENT / "Polygon").glob("*.shp"))).to_crs(CRS)[["geometry"]]
    domain = aoi.geometry.union_all()
    source_polygon = original.geometry.union_all()
    if not domain.is_valid or not source_polygon.is_valid:
        raise ValueError("A project reference polygon is invalid.")
    candidates = pd.read_csv(ROOT / "outputs/downstream_graph/boundary_candidates.csv")
    candidates = candidates.dropna(subset=["entry_lon", "entry_lat"])
    points = candidates.groupby(["cell_id", "entry_lon", "entry_lat"], as_index=False)["release_id"].agg(",".join)
    inlets = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points.entry_lon, points.entry_lat),
                             crs="OGC:CRS84").to_crs(CRS)
    geopackage = out / "geometry_references.gpkg"
    aoi.to_file(geopackage, layer="copernicus_aoi_reference", index=False)
    original.to_file(geopackage, layer="original_72h_polygon", index=False)
    inlets.to_file(geopackage, layer="inlet_candidates", index=False)

    step, pad = 30, 500
    left, bottom, right, top = domain.bounds
    left, bottom = np.floor((np.array([left, bottom])-pad)/step)*step
    right, top = np.ceil((np.array([right, top])+pad)/step)*step
    transform = from_origin(left, top, step, step)
    shape = (round((top-bottom)/step), round((right-left)/step))
    inside = geometry_mask([domain], shape, transform, invert=True)
    terrain = np.full(shape, -9999, dtype="float32")
    dem_files = []
    for file in sorted((RAW / "DEM").glob("*FABDEM*.tif")):
        with rasterio.open(file) as src:
            w, s, e, n = transform_bounds(src.crs, CRS, *src.bounds)
            if e <= left or n <= bottom or w >= right or s >= top:
                continue
            dem_files.append(file.name)
            tile = np.full_like(terrain, -9999)
            reproject(rasterio.band(src, 1), tile, dst_transform=transform, dst_crs=CRS,
                      dst_nodata=-9999, resampling=Resampling.bilinear)
            np.copyto(terrain, tile, where=np.isfinite(tile) & (tile != -9999))

    cover = np.zeros(shape, dtype="uint8")
    with rasterio.open(EVENT / "land-cover/landcover_esa_utm49n_30m.tif") as src:
        reproject(rasterio.band(src, 1), cover, dst_transform=transform, dst_crs=CRS,
                  dst_nodata=0, resampling=Resampling.nearest)

    for name, grid, nodata in [("terrain_fabdem_30m", terrain, -9999), ("landcover_worldcover_30m", cover, 0)]:
        if not np.any(inside & (grid != nodata)):
            raise ValueError(f"{name} does not cover the pilot area")
        with rasterio.open(out / f"{name}.tif", "w", driver="GTiff", crs=CRS, transform=transform,
                           height=shape[0], width=shape[1], count=1, dtype=grid.dtype,
                           nodata=nodata, compress="deflate", tiled=True) as dst:
            dst.write(grid, 1)

    return {
        "horizontal_crs": CRS, "pixel_size_m": step, "extent_m": [left, bottom, right, top],
        "dem_source_tiles": dem_files, "copernicus_aoi_pixel_count": int(inside.sum()),
        "terrain_missing_pixels_in_aoi": int((inside & (terrain == -9999)).sum()),
        "landcover_missing_pixels_in_aoi": int((inside & (cover == 0)).sum()),
        "original_72h_polygon_overlap_fraction_of_aoi": source_polygon.intersection(domain).area / domain.area,
        "candidate_cells": points.cell_id.tolist(),
        "geometry_is_reference_only": True,
    }


def inspect_rain(out):
    source_dir = EVENT / "rain-fall"
    rain = out / "rain_reference.dss"
    source_dss = source_dir / "chirps_precip_utm49n_hourly.dss"
    shutil.copyfile(source_dss, rain)
    with rasterio.open(source_dir / "chirps_precip_utm49n_20251027_total.tif") as raster:
        daily = raster.read(1, masked=True)
        reference_transform = raster.transform
    entries, amount, undated = [], None, []
    with HecDss.Open(str(rain.resolve()), mode="r") as dss:
        for path in dss.search_path(sort=True):
            _, _, _, variable, start, end, product, _ = path.split("/")
            if variable != "PRECIPITATION" or not (start and end):
                undated.append(path)
                continue
            grid = dss.read_grid(path)
            data = np.ma.masked_invalid(np.ma.asarray(grid.read()))
            data = np.ma.masked_equal(data, grid.nodata)
            if (rasterio.crs.CRS.from_wkt(grid.crs).to_string() != CRS or
                    data.shape != daily.shape or grid.transform != reference_transform or
                    grid.data_units.upper() != "MM" or grid.data_type != "per-cum"):
                raise ValueError("DSS grid and source daily raster metadata disagree.")
            entries.append(dict(path=path, start_label=start, end_label=end, units=grid.data_units,
                                tzid=grid.tzid, tzoffset=grid.tzoffset, max_mm=float(data.max())))
            amount = data.copy() if amount is None else amount + data
    # The DSS library may update bookkeeping even during a read-only catalog operation.
    shutil.copyfile(source_dss, rain)
    if not entries:
        raise ValueError("No dated precipitation grid in the DSS catalog.")
    pd.DataFrame(entries).to_csv(out / "rain_dss_catalog.csv", index=False)
    wet = (daily > 0) & ~np.ma.getmaskarray(amount)
    ratio = (amount[wet] / daily[wet]).compressed()
    return {
        "dated_intervals": len(entries), "undated_paths": undated,
        "first_start_label": entries[0]["start_label"], "last_end_label": entries[-1]["end_label"],
        "grid_cell_size_m": 1000, "sum_over_daily_rain_ratio_median": float(np.median(ratio)),
        "sum_over_daily_rain_ratio_min": float(ratio.min()), "sum_over_daily_rain_ratio_max": float(ratio.max()),
        "tzid_present": any(entry["tzid"] for entry in entries),
        "rain_series_valid_for_full_window": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/hecras_202510")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        working = Path(tmp)
        report = {
            "status": "prepared_inputs_not_ready_to_run",
            "series": prepare_series(working),
            "spatial": prepare_spatial(working),
            "rain": inspect_rain(working),
            "pending": [
                "Verified inflow hydrographs and face locations on the hydraulic mesh",
                "Outlet water levels or tidal boundaries on the same vertical datum",
                "Full-window, time-verified precipitation and initial state",
                "Hydraulic terrain and structure checks, roughness, 2D mesh and HEC-RAS plan",
            ],
        }
        for file in working.iterdir():
            os.replace(file, output / file.name)
        manifest = working / "preflight.json"
        manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(manifest, output / manifest.name)
    print(f"Prepared input package: {output}")
    print("HEC-RAS plan and simulation have not been run.")


if __name__ == "__main__":
    main()
