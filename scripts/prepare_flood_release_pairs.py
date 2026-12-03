"""Pair historical hourly reservoir operations with two georeferenced flood snapshots."""

import json
from uuid import uuid4

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from netCDF4 import Dataset, num2date
from rasterio.warp import transform

from prepare_flood200m_depth_snapshot import OUTPUT as DEPTH_DATA
from prepare_kaggle_flood200m import CRS, GRAPH, LABEL, PILOT, ROOT, flood_labels, sar_feature


TRAMI = ROOT / "data/processed/trami_2024"
TRAMI_FLOOD = TRAMI / "flood_labels/MBRSC_VIETNAM_FLOOD_27TH_OCTOBER_SHP.zip"
HISTORY = PILOT / "hydropower_clean_unresolved_flags_2024_2026.csv.gz"
VERIFIED = PILOT / "discharge_4_dams_72h_verified.csv"
OUTPUT = ROOT / "data/processed/flood_release_pairs"
TZ = "Asia/Ho_Chi_Minh"
SITES = ("AV", "DM", "SB", "ST")
RELEASE = [f"{site}_Q_{part}_m3s" for site in SITES for part in ("may", "tran")]
INFLOW = [f"{site}_Q_den_m3s" for site in SITES]
STAGE = [f"{site}_mucnuoc_m" for site in SITES]
OPERATIONS = RELEASE + INFLOW + STAGE
ROUTES = {
    "AV_to_VG_m3s": ("AV_Q_may_m3s", "AV_Q_tran_m3s"),
    "DM_spill_to_VG_m3s": ("DM_Q_tran_m3s",),
    "DM_turbine_to_TB_m3s": ("DM_Q_may_m3s",),
    "SB_to_VG_m3s": ("SB_Q_may_m3s", "SB_Q_tran_m3s"),
    "ST_to_TB_m3s": ("ST_Q_may_m3s", "ST_Q_tran_m3s"),
}
RAINS = ("chirps_1_complete_utc_day_mm", "chirps_2_complete_utc_days_mm")


def local_path(path):
    return path.relative_to(ROOT).as_posix()


def operation_table(path, aliases=None):
    frame = pd.read_csv(path)
    if aliases:
        frame = frame.rename(columns=aliases)
    frame.index = pd.DatetimeIndex(frame.pop("timestamp")).tz_localize(TZ)
    if frame.index.has_duplicates:
        raise ValueError(f"Duplicate hours in {path}")
    frame[RELEASE + INFLOW] = frame[RELEASE + INFLOW].where(frame[RELEASE + INFLOW] >= 0)
    return frame[OPERATIONS]


def operations_before(acquisition, history, verified):
    # Drop the record for a partially elapsed hour because its sampling convention is unknown.
    cutoff = acquisition.floor("h")
    times = pd.date_range(end=cutoff - pd.Timedelta(hours=1), periods=72, freq="h")
    h = history.reindex(times)
    v = verified.reindex(times)
    if ((h[RELEASE] - v[RELEASE]).abs() > 1e-6).any().any():
        raise ValueError(f"The two release sources disagree near {acquisition}")
    values = v.combine_first(h)[OPERATIONS]
    for name, columns in ROUTES.items():
        values[name] = values[list(columns)].sum(axis=1, min_count=len(columns))
    values["release_source"] = np.select(
        [v[RELEASE].notna().all(axis=1), h[RELEASE].notna().all(axis=1)],
        ["verified_72h", "historical_qc"], default="incomplete"
    )
    values["hours_before_image"] = (acquisition - times).total_seconds() / 3600
    values.index.name = "timestamp_ict"
    return values, cutoff


def chirps_before(acquisition, xy):
    day_boundary = acquisition.tz_convert("UTC").normalize()
    days = pd.date_range(end=day_boundary - pd.Timedelta(days=1), periods=2, freq="D")
    path, = (ROOT / "data/raw").glob(f"*/chirps-v2.0.{acquisition.year}.days_p25.nc")
    lon, lat = transform(CRS, "EPSG:4326", xy[:, 0], xy[:, 1])
    # netCDF4 on Windows cannot open the Vietnamese directory name directly.
    with Dataset("CHIRPS", memory=path.read_bytes()) as data:
        ts = data.variables["time"]
        file_days = pd.DatetimeIndex(num2date(
            ts[:], ts.units, ts.calendar, only_use_cftime_datetimes=False
        )).tz_localize("UTC")
        indices = file_days.get_indexer(days)
        if (indices < 0).any():
            raise ValueError(f"Missing daily CHIRPS values for {acquisition}")
        x = np.asarray(data.variables["longitude"][:])
        y = np.asarray(data.variables["latitude"][:])
        for axis in (x, y):
            if not np.allclose(np.diff(axis), 0.25):
                raise ValueError("Expected the native ascending 0.25° CHIRPS grid.")
        cols = np.rint((np.asarray(lon) - x[0]) / 0.25).astype(int)
        rows = np.rint((np.asarray(lat) - y[0]) / 0.25).astype(int)
        if (cols.min() < 0 or cols.max() >= x.size or rows.min() < 0 or rows.max() >= y.size):
            raise ValueError("Graph centers lie outside the CHIRPS grid.")
        precip = data.variables["precip"][indices,
                                         rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        local = precip[:, rows - rows.min(), cols - cols.min()].filled(np.nan)
    return np.column_stack([local[-1], local.sum(axis=0)]).astype(np.float32), {
        "source": local_path(path), "utc_dates": [f"{d:%Y-%m-%d}" for d in days],
        "resolution_deg": 0.25,
    }


def trami_footprint(xy, cell_area):
    """Positive mapped footprint only. The shapefile carries no evaluated-area mask."""
    cells = shapely.box(xy[:, 0] - 100, xy[:, 1] - 100, xy[:, 0] + 100, xy[:, 1] + 100)
    shapes = gpd.read_file(TRAMI_FLOOD).to_crs(CRS).geometry
    bounds = shapely.box(*shapely.total_bounds(cells))
    within = shapes[shapes.intersects(bounds)]
    merged = shapely.union_all(shapely.make_valid(within.to_numpy()))
    polygons = shapely.get_parts(merged)
    cell_ix, poly_ix = shapely.STRtree(polygons).query(cells, predicate="intersects")
    intersections = shapely.intersection(cells[cell_ix], polygons[poly_ix])
    areas = np.bincount(cell_ix, weights=shapely.area(intersections), minlength=len(cells))
    return np.where(areas > 0, (areas / cell_area).clip(0, 1), np.nan).astype(np.float32)


def depth_snapshot(cell_ids, xy):
    with np.load(DEPTH_DATA / "vgtb_depth_snapshot_200m.npz", allow_pickle=False) as depth:
        ids = pd.Index(cell_ids).get_indexer(depth["cell_id"])
        if (ids < 0).any() or not np.array_equal(xy[ids], depth["xy_m"]):
            raise ValueError("The 2025 depth snapshot does not match the 200 m graph.")
        values = np.full(len(cell_ids), np.nan, dtype=np.float32)
        values[ids] = depth["depth_m"]
        return values


def build():
    with np.load(GRAPH, allow_pickle=False) as graph:
        metadata = json.loads(graph["metadata_json"].item())
        if metadata["crs"] != CRS or metadata["geometry"]["cell_size_m"] != 200:
            raise ValueError(f"Expected the 200 m graph in {CRS}.")
        arrays = {k: graph[k] for k in (
            "cell_id", "pos_m", "area_m2", "elevation_m", "landcover_code",
            "landcover_valid", "edge_index", "edge_attr", "edge_features",
        )}
    xy, area = arrays["pos_m"], arrays["area_m2"]
    history = operation_table(HISTORY)
    aliases = {f"{site}_Z_ho_m": stage for site, stage in zip(SITES, STAGE)}
    verified = operation_table(VERIFIED, aliases)

    sat24 = TRAMI / "satellite"
    sat25 = PILOT / "satellite/sentinel1_boundary_pair"
    pair24 = json.loads((sat24 / "pair.json").read_text(encoding="utf-8"))
    pair25 = json.loads((sat25 / "pair.json").read_text(encoding="utf-8"))
    provenance = pd.read_csv(LABEL.with_name("notebook04_label_provenance.csv"))
    reference_utc, = provenance.loc[provenance["type"] == "observedEventA", "timestamp_utc"]
    observations = (
        ("trami_2024", pair24["scenes"][1]["start_utc"], sat24, pair24),
        ("october_2025", reference_utc, sat25, pair25),
    )
    exact = np.full(len(xy), np.nan, dtype=np.float32)
    labeled, exact_values = flood_labels(xy)
    exact[labeled] = exact_values
    paired_2024 = trami_footprint(xy, area)
    depth_2025 = depth_snapshot(arrays["cell_id"], xy)
    if not np.isfinite(paired_2024).any() or (np.isfinite(depth_2025) & ~np.isfinite(exact)).any():
        raise ValueError("Missing Trami detections or inconsistent Copernicus depth coverage.")
    fractions = [paired_2024, exact]
    depth = np.stack([np.full_like(depth_2025, np.nan), depth_2025])
    label_kind = np.stack([np.isfinite(paired_2024) * 2, np.isfinite(exact)]).astype(np.uint8)

    records, history_csv, q, rain, radar, operation = [], [], [], [], [], []
    for (event, utc, satellite, pair), mapped, estimated_depth in zip(observations, fractions, depth):
        acquisition = pd.Timestamp(utc).tz_convert(TZ)
        sat_before, sat_during = pair["scenes"]
        before_path = satellite / sat_before["file"]
        vv = sar_feature(xy, before_path)
        weather, weather_source = chirps_before(acquisition, xy)
        series, cutoff = operations_before(acquisition, history, verified)
        release = series[list(ROUTES)].to_numpy(dtype=np.float32)
        present = np.isfinite(release).all(axis=1)
        positive = mapped > 0
        q.append(release)
        operation.append(series[OPERATIONS].to_numpy(dtype=np.float32))
        rain.append(weather)
        radar.append(vv)
        history_csv.append(series.assign(event_id=event).reset_index())
        records.append({
            "event_id": event, "acquisition_local": acquisition.isoformat(),
            "acquisition_time_basis": (
                "Matching Sentinel-1 RTC scene start; MBRSC publishes the date only."
                if event == "trami_2024" else "Copernicus EMSR848 AOI03 label provenance."
            ),
            "before_scene": sat_before, "during_scene": sat_during,
            "release_cutoff_local_exclusive": cutoff.isoformat(),
            "complete_release_hours": int(present.sum()),
            "incomplete_release_hours": [t.isoformat() for t in series.index[~present]],
            "source_hours": series["release_source"].value_counts().to_dict(),
            "label_source": local_path(TRAMI_FLOOD if event == "trami_2024" else LABEL),
            "cells_with_mapped_fraction": int(np.isfinite(mapped).sum()),
            "cells_with_mapped_flood": int(positive.sum()),
            "cells_with_no_detected_flood_in_valid_reference": int((mapped == 0).sum()),
            "mapped_flood_area_in_valid_graph_cells_km2": round(float(np.nansum(area * mapped) / 1e6), 4),
            "cells_with_estimated_depth": int(np.isfinite(estimated_depth).sum()),
            "cells_with_valid_preflood_vv": int(np.isfinite(vv).sum()),
            "cells_with_valid_chirps": int(np.isfinite(weather).all(axis=1).sum()),
            "rainfall": weather_source,
        })

    q, operation, rain, radar = map(np.stack, (q, operation, rain, radar))
    table = pd.concat(history_csv, ignore_index=True)
    arrays.update(
        event_id=np.asarray([row[0] for row in observations]),
        release_m3s=q, release_valid=np.isfinite(q), release_channel=np.asarray(list(ROUTES)),
        operation=operation, operation_valid=np.isfinite(operation),
        operation_channel=np.asarray(OPERATIONS),
        release_timestamp_ict=np.asarray([value.isoformat() for value in table["timestamp_ict"]]).reshape(-1, 72),
        rain_mm=rain, rain_channel=np.asarray(RAINS), vv_before_db=radar,
        mapped_flood_fraction=np.stack(fractions), extent_label_kind=label_kind,
        estimated_max_depth_m=depth, depth_valid=np.isfinite(depth),
    )
    manifest = {
        "crs": CRS, "cell_size_m": 200, "cells": len(xy), "events": records,
        "extent_label_kind": {
            "0": "Unknown. Exclude from supervised flood loss.",
            "1": "Copernicus fraction, including zero, when all 100 reference pixels are valid.",
            "2": "MBRSC mapped footprint fraction (positive only); standing water may be included.",
        },
        "estimated_max_depth_m": "Copernicus cell maximum of the estimated depth at the 2025 image time.",
        "release": "Five branches at the four sources, with no downstream travel-time adjustment.",
        "sources": {
            "graph": local_path(GRAPH), "history": local_path(HISTORY), "verified": local_path(VERIFIED),
            "trami_publication": "https://sentinel-asia.org/EO/2024/article20241027VN.html",
            "copernicus": "https://mapping.emergency.copernicus.eu/activations/EMSR848/",
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Windows preserves a file's ACL on rename. Inherit the project's normal
    # permissions here so that a separate Jupyter user can read the exports.
    staging = OUTPUT / f".build-{uuid4().hex}"
    staging.mkdir()
    try:
        np.savez_compressed(staging / "flood_release_pairs_200m.npz", **arrays)
        table.to_csv(staging / "release_history_72h.csv", index=False)
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
        for path in staging.iterdir():
            path.replace(OUTPUT / path.name)
    finally:
        for path in staging.iterdir():
            path.unlink()
        staging.rmdir()
    for event in records:
        print(f"{event['event_id']}: {event['complete_release_hours']}/72 release hours, "
              f"{event['cells_with_mapped_fraction']} cells with mapped fractions, "
              f"{event['cells_with_estimated_depth']} cells with depth estimates.")


if __name__ == "__main__":
    build()
